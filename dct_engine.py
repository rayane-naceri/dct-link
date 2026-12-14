import os
import zlib
import struct
import subprocess
import wave
import numpy as np
import cv2
from skimage.metrics import peak_signal_noise_ratio as psnr_metric
from skimage.metrics import structural_similarity as ssim_metric
import imageio_ffmpeg

# مصفوفة تكميم الإضاءة (Luminance Y)
QUANT_Y = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99]
], dtype=np.float32)

# مصفوفة تكميم الألوان (Chrominance Cr/Cb)
QUANT_C = np.array([
    [17, 18, 24, 47, 99, 99, 99, 99],
    [18, 21, 26, 66, 99, 99, 99, 99],
    [24, 26, 56, 99, 99, 99, 99, 99],
    [47, 66, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99]
], dtype=np.float32)

ZIGZAG_INDICES = np.array([
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63
], dtype=np.int32)

INV_ZIGZAG_INDICES = np.argsort(ZIGZAG_INDICES)


def _create_dct_matrix():
    """بناء مصفوفة التحويل القياسية DCT 8x8 مرة واحدة لتسريع الحسابات المصفوفية"""
    T = np.zeros((8, 8), dtype=np.float32)
    for i in range(8):
        for j in range(8):
            if i == 0:
                T[i, j] = 1.0 / np.sqrt(8.0)
            else:
                T[i, j] = np.sqrt(2.0 / 8.0) * np.cos(((2 * j + 1) * i * np.pi) / 16.0)
    return T


DCT_MAT = _create_dct_matrix()
DCT_MAT_T = DCT_MAT.T


def get_quant_matrix(base_matrix, quality):
    q = max(1, min(100, int(quality)))
    scale = 5000 / q if q < 50 else 200 - 2 * q
    q_mat = np.floor((base_matrix * scale + 50) / 100)
    q_mat[q_mat < 1] = 1
    return q_mat


def rle_encode_stream(coeffs_1d):
    non_zero_idx = np.nonzero(coeffs_1d)[0]
    if len(non_zero_idx) == 0:
        return struct.pack(">I", 0)
    prev_indices = np.concatenate(([-1], non_zero_idx[:-1]))
    zero_runs = (non_zero_idx - prev_indices - 1).astype(np.uint16)
    values = coeffs_1d[non_zero_idx].astype(np.int16)
    header = struct.pack(">I", len(values))
    return header + zero_runs.tobytes() + values.tobytes()


def rle_decode_stream(buf, offset, total_len):
    count = struct.unpack(">I", buf[offset:offset+4])[0]
    offset += 4
    out = np.zeros(total_len, dtype=np.int16)
    if count == 0:
        return out, offset
    runs_bytes = count * 2
    vals_bytes = count * 2
    zero_runs = np.frombuffer(buf[offset:offset+runs_bytes], dtype=np.uint16)
    offset += runs_bytes
    values = np.frombuffer(buf[offset:offset+vals_bytes], dtype=np.int16)
    offset += vals_bytes
    positions = np.cumsum(zero_runs.astype(np.int64) + 1) - 1
    out[positions] = values
    return out, offset


def _encode_plane_dct(plane_float, q_mat):
    """ضغط مستوى كامل باستخدام الضرب المصفوفي المتجهي بدون حلقات تكرارية"""
    h, w = plane_float.shape
    pad_h = (8 - h % 8) % 8
    pad_w = (8 - w % 8) % 8
    padded = np.pad(plane_float, ((0, pad_h), (0, pad_w)), mode="edge")
    ph, pw = padded.shape

    blocks = padded.reshape(ph // 8, 8, pw // 8, 8).swapaxes(1, 2).reshape(-1, 8, 8)
    dct_blocks = np.matmul(np.matmul(DCT_MAT, blocks), DCT_MAT_T)
    q_blocks = np.round(dct_blocks / q_mat[None, :, :]).astype(np.int16).reshape(-1, 64)
    zz_blocks = q_blocks[:, ZIGZAG_INDICES]

    return rle_encode_stream(zz_blocks.ravel())


def _decode_plane_dct(rle_buf, offset, orig_shape, q_mat):
    """فك ضغط مستوى كامل باستخدام IDCT المصفوفي المتجهي"""
    h, w = orig_shape
    ph = h + (8 - h % 8) % 8
    pw = w + (8 - w % 8) % 8
    total_coeffs = (ph // 8) * (pw // 8) * 64
    flat_zz, new_offset = rle_decode_stream(rle_buf, offset, total_coeffs)

    q_blocks = flat_zz.reshape(-1, 64)[:, INV_ZIGZAG_INDICES].reshape(-1, 8, 8).astype(np.float32)
    dequant_blocks = q_blocks * q_mat[None, :, :]
    rec_blocks = np.matmul(np.matmul(DCT_MAT_T, dequant_blocks), DCT_MAT)

    rec_padded = rec_blocks.reshape(ph // 8, pw // 8, 8, 8).swapaxes(1, 2).reshape(ph, pw)
    return rec_padded[:h, :w], new_offset


def pack_rom_v2(media_type, width, height, quality, payload_bytes, frames=1, fps=0, sample_rate=0, channels=0, mdct_win=0):
    compressed_payload = zlib.compress(payload_bytes, level=6)
    header = struct.pack(
        ">4sBBBBHHIHI BBI",
        b"ROM2", 2, media_type, 1, int(quality),
        width, height, frames, fps, sample_rate, channels, mdct_win,
        len(compressed_payload)
    )
    return header + compressed_payload


# ==================== 1. محرك الصور (ROM v2 Image) ====================
def compress_image_dct(input_path, output_rom_path, quality=40):
    img = cv2.imread(input_path)
    if img is None:
        raise ValueError("Impossible de lire l'image source.")
    h, w, _ = img.shape

    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb).astype(np.float32) - 128.0
    Y = ycrcb[:, :, 0]
    Cr_sub = cv2.resize(ycrcb[:, :, 1], (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
    Cb_sub = cv2.resize(ycrcb[:, :, 2], (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)

    q_y = get_quant_matrix(QUANT_Y, quality)
    q_c = get_quant_matrix(QUANT_C, quality)

    raw_payload = (
        _encode_plane_dct(Y, q_y) +
        _encode_plane_dct(Cr_sub, q_c) +
        _encode_plane_dct(Cb_sub, q_c)
    )
    rom_binary = pack_rom_v2(media_type=1, width=w, height=h, quality=quality, payload_bytes=raw_payload)
    with open(output_rom_path, "wb") as f:
        f.write(rom_binary)
    return len(rom_binary)


def decompress_image_dct(rom_path, output_image_path):
    with open(rom_path, "rb") as f:
        data = f.read()

    magic, ver, m_type, flags, quality, w, h, frames, fps, sr, ch, win, p_len = struct.unpack(
        ">4sBBBBHHIHI BBI", data[:28]
    )
    raw_payload = zlib.decompress(data[28:28 + p_len])
    q_y = get_quant_matrix(QUANT_Y, quality)
    q_c = get_quant_matrix(QUANT_C, quality)
    hc, wc = max(1, h // 2), max(1, w // 2)

    offset = 0
    Y_rec, offset = _decode_plane_dct(raw_payload, offset, (h, w), q_y)
    Cr_sub, offset = _decode_plane_dct(raw_payload, offset, (hc, wc), q_c)
    Cb_sub, offset = _decode_plane_dct(raw_payload, offset, (hc, wc), q_c)

    Cr_rec = cv2.resize(Cr_sub, (w, h), interpolation=cv2.INTER_CUBIC)
    Cb_rec = cv2.resize(Cb_sub, (w, h), interpolation=cv2.INTER_CUBIC)
    ycrcb = np.clip(np.stack([Y_rec, Cr_rec, Cb_rec], axis=-1) + 128.0, 0, 255).astype(np.uint8)
    cv2.imwrite(output_image_path, cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR))


# ==================== 2. محرك الصوت الأصيل (MDCT Codec) ====================
def _build_mdct_matrix(N):
    M = N // 2
    n = np.arange(N)[None, :]
    k = np.arange(M)[:, None]
    win = np.sin(np.pi / N * (np.arange(N) + 0.5))
    cos_mat = np.cos(np.pi / M * (n + 0.5 + M / 2.0) * (k + 0.5))
    return (cos_mat * win[None, :]).astype(np.float32), win.astype(np.float32)


def compress_audio_mdct_bytes(pcm_float, sample_rate, quality=40, N=1024):
    M = N // 2
    orig_len = len(pcm_float)
    pad_len = (M - (orig_len % M)) % M + M
    padded = np.pad(pcm_float, (M, pad_len), mode="constant")
    num_frames = (len(padded) - N) // M + 1

    mdct_mat, _ = _build_mdct_matrix(N)
    freq_weights = np.linspace(1.0, 6.0, M, dtype=np.float32)
    q_step = (105 - max(10, min(95, quality))) * 18.0 * freq_weights

    frames = np.lib.stride_tricks.sliding_window_view(padded, N)[::M][:num_frames]
    coeffs = frames @ mdct_mat.T
    q_coeffs = np.round(coeffs / q_step[None, :]).astype(np.int16)

    meta = struct.pack(">IIH", orig_len, num_frames, N)
    return meta + rle_encode_stream(q_coeffs.ravel())


def decompress_audio_mdct_bytes(buf, offset, quality=40):
    orig_len, num_frames, N = struct.unpack(">IIH", buf[offset:offset+10])
    offset += 10
    M = N // 2
    flat_q, new_offset = rle_decode_stream(buf, offset, num_frames * M)
    q_coeffs = flat_q.reshape(num_frames, M).astype(np.float32)

    mdct_mat, win = _build_mdct_matrix(N)
    freq_weights = np.linspace(1.0, 6.0, M, dtype=np.float32)
    q_step = (105 - max(10, min(95, quality))) * 18.0 * freq_weights

    dequant = q_coeffs * q_step[None, :]
    rec_frames = (2.0 / M) * (dequant @ mdct_mat) * win[None, :]

    out_padded = np.zeros((num_frames - 1) * M + N, dtype=np.float32)
    for i in range(num_frames):
        out_padded[i * M : i * M + N] += rec_frames[i]

    rec_pcm = np.clip(out_padded[M : M + orig_len], -32768.0, 32767.0).astype(np.int16)
    return rec_pcm, new_offset


def compress_audio_rom_native(input_audio_path, output_rom_path, quality=40):
    """ضغط ملف صوتي مستقل بتحويل MDCT وتخزينه داخل حاوية .ROM v2"""
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    temp_wav = output_rom_path + ".in.wav"
    sample_rate = 22050

    cmd = [ffmpeg_exe, "-y", "-i", input_audio_path, "-vn", "-ac", "1", "-ar", str(sample_rate), temp_wav]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

    with wave.open(temp_wav, "rb") as wf:
        pcm_int16 = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
    os.remove(temp_wav)

    audio_blob = compress_audio_mdct_bytes(pcm_int16.astype(np.float32), sample_rate, quality=quality, N=1024)
    rec_pcm, _ = decompress_audio_mdct_bytes(audio_blob, 0, quality=quality)

    noise = pcm_int16.astype(np.float64) - rec_pcm.astype(np.float64)
    p_sig = np.mean(pcm_int16.astype(np.float64) ** 2)
    p_noise = np.mean(noise ** 2) + 1e-9
    audio_snr = round(float(10 * np.log10(p_sig / p_noise)), 2)

    rom_binary = pack_rom_v2(
        media_type=3, width=0, height=0, quality=quality,
        payload_bytes=audio_blob, frames=0, fps=0,
        sample_rate=sample_rate, channels=1, mdct_win=10
    )
    with open(output_rom_path, "wb") as f:
        f.write(rom_binary)

    return len(rom_binary), audio_snr


def decompress_audio_rom_native(rom_path, output_wav_path):
    """فك ضغط ملف صوتي .ROM v2 عبر Inverse MDCT إلى WAV للمعاينة"""
    with open(rom_path, "rb") as f:
        data = f.read()

    magic, ver, m_type, flags, quality, w, h, frames, fps, sr, ch, win, p_len = struct.unpack(
        ">4sBBBBHHIHI BBI", data[:28]
    )
    raw_payload = zlib.decompress(data[28:28 + p_len])
    rec_pcm, _ = decompress_audio_mdct_bytes(raw_payload, 0, quality=quality)

    with wave.open(output_wav_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(rec_pcm.tobytes())


# ==================== 3. محرك الفيديو + الصوت الأصيل (.ROM v2) ====================
def compress_video_rom_native(input_video_path, output_rom_path, quality=40, max_frames=None):
    """ضغط كامل الفيديو (I-Frames + Delta P-Frames + DCT 8x8) والصوت (MDCT) داخل ملف .ROM أصيل"""
    cap = cv2.VideoCapture(input_video_path)
    if not cap.isOpened():
        raise ValueError("Impossible d'ouvrir la vidéo source.")

    fps = max(1, int(round(cap.get(cv2.CAP_PROP_FPS) or 24)))
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    w = orig_w if orig_w <= 480 else 480
    h = int(round(orig_h * (w / orig_w)))
    w -= w % 2
    h -= h % 2

    q_y = get_quant_matrix(QUANT_Y, quality)
    q_c = get_quant_matrix(QUANT_C, quality)
    q_y_delta = np.maximum(1, q_y * 0.85)
    q_c_delta = np.maximum(1, q_c * 0.85)

    frame_streams = []
    ref_Y = ref_Cr = ref_Cb = None
    frame_idx = 0
    gop_size = 15

    orig_frames_eval = []
    rec_frames_eval = []

    while max_frames is None or frame_idx < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        if (frame.shape[1], frame.shape[0]) != (w, h):
            frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)

        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb).astype(np.float32) - 128.0
        Y = ycrcb[:, :, 0]
        Cr_sub = cv2.resize(ycrcb[:, :, 1], (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        Cb_sub = cv2.resize(ycrcb[:, :, 2], (w // 2, h // 2), interpolation=cv2.INTER_AREA)

        is_iframe = (frame_idx % gop_size == 0)
        if is_iframe:
            f_type = b"I"
            s_y = _encode_plane_dct(Y, q_y)
            s_cr = _encode_plane_dct(Cr_sub, q_c)
            s_cb = _encode_plane_dct(Cb_sub, q_c)
            ref_Y, _ = _decode_plane_dct(s_y, 0, (h, w), q_y)
            ref_Cr, _ = _decode_plane_dct(s_cr, 0, (h // 2, w // 2), q_c)
            ref_Cb, _ = _decode_plane_dct(s_cb, 0, (h // 2, w // 2), q_c)
        else:
            f_type = b"P"
            s_y = _encode_plane_dct(Y - ref_Y, q_y_delta)
            s_cr = _encode_plane_dct(Cr_sub - ref_Cr, q_c_delta)
            s_cb = _encode_plane_dct(Cb_sub - ref_Cb, q_c_delta)
            d_y, _ = _decode_plane_dct(s_y, 0, (h, w), q_y_delta)
            d_cr, _ = _decode_plane_dct(s_cr, 0, (h // 2, w // 2), q_c_delta)
            d_cb, _ = _decode_plane_dct(s_cb, 0, (h // 2, w // 2), q_c_delta)
            ref_Y = np.clip(ref_Y + d_y, -128.0, 127.0)
            ref_Cr = np.clip(ref_Cr + d_cr, -128.0, 127.0)
            ref_Cb = np.clip(ref_Cb + d_cb, -128.0, 127.0)

        frame_streams.append(f_type + s_y + s_cr + s_cb)

        if frame_idx % 30 == 0:
            orig_frames_eval.append(frame)
            cr_full = cv2.resize(ref_Cr, (w, h), interpolation=cv2.INTER_CUBIC)
            cb_full = cv2.resize(ref_Cb, (w, h), interpolation=cv2.INTER_CUBIC)
            rec_bgr = cv2.cvtColor(
                np.clip(np.stack([ref_Y, cr_full, cb_full], axis=-1) + 128.0, 0, 255).astype(np.uint8),
                cv2.COLOR_YCrCb2BGR
            )
            rec_frames_eval.append(rec_bgr)

        frame_idx += 1
    cap.release()

    # استخراج وضغط الصوت الكامل عبر MDCT
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    temp_wav = output_rom_path + ".tmp.wav"
    sample_rate = 16000
    audio_blob = b""
    audio_snr = 0.0

    cmd_extract = [
        ffmpeg_exe, "-y", "-i", input_video_path,
        "-vn", "-ac", "1", "-ar", str(sample_rate), temp_wav
    ]
    res_wav = subprocess.run(cmd_extract, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if res_wav.returncode == 0 and os.path.exists(temp_wav):
        with wave.open(temp_wav, "rb") as wf:
            pcm_int16 = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
        os.remove(temp_wav)
        if len(pcm_int16) > 1024:
            audio_blob = compress_audio_mdct_bytes(pcm_int16.astype(np.float32), sample_rate, quality=quality, N=1024)
            rec_pcm, _ = decompress_audio_mdct_bytes(audio_blob, 0, quality=quality)
            noise = pcm_int16.astype(np.float64) - rec_pcm.astype(np.float64)
            p_sig = np.mean(pcm_int16.astype(np.float64) ** 2)
            p_noise = np.mean(noise ** 2) + 1e-9
            audio_snr = round(float(10 * np.log10(p_sig / p_noise)), 2)

    has_audio = 1 if len(audio_blob) > 0 else 0
    full_payload = struct.pack(">I", len(audio_blob)) + audio_blob + b"".join(frame_streams)

    rom_binary = pack_rom_v2(
        media_type=2, width=w, height=h, quality=quality,
        payload_bytes=full_payload, frames=frame_idx, fps=fps,
        sample_rate=sample_rate if has_audio else 0,
        channels=has_audio, mdct_win=10 if has_audio else 0
    )
    with open(output_rom_path, "wb") as f:
        f.write(rom_binary)

    psnr_avg = round(float(np.mean([psnr_metric(o, r, data_range=255) for o, r in zip(orig_frames_eval, rec_frames_eval)])), 2)
    ssim_avg = round(float(np.mean([ssim_metric(o, r, channel_axis=2, data_range=255) for o, r in zip(orig_frames_eval, rec_frames_eval)])), 4)

    return {
        "rom_bytes": len(rom_binary),
        "frames_count": frame_idx,
        "fps": fps,
        "psnr_db": psnr_avg,
        "ssim": ssim_avg,
        "audio_snr_db": audio_snr if has_audio else None,
        "has_audio": bool(has_audio)
    }


def decompress_video_rom_native(rom_path, output_mp4_path):
    """فك ضغط ملف الفيديو والصوت الأصيل .ROM v2 وإعادة بنائه كاملاً للعرض"""
    with open(rom_path, "rb") as f:
        data = f.read()

    magic, ver, m_type, flags, quality, w, h, frames, fps, sr, ch, win, p_len = struct.unpack(
        ">4sBBBBHHIHI BBI", data[:28]
    )
    raw_payload = zlib.decompress(data[28:28 + p_len])

    audio_len = struct.unpack(">I", raw_payload[:4])[0]
    offset = 4
    temp_wav = output_mp4_path + ".dec.wav"
    has_audio = False

    if audio_len > 0:
        rec_pcm, _ = decompress_audio_mdct_bytes(raw_payload[offset:offset+audio_len], 0, quality=quality)
        with wave.open(temp_wav, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(rec_pcm.tobytes())
        has_audio = True
    offset += audio_len

    q_y = get_quant_matrix(QUANT_Y, quality)
    q_c = get_quant_matrix(QUANT_C, quality)
    q_y_delta = np.maximum(1, q_y * 0.85)
    q_c_delta = np.maximum(1, q_c * 0.85)

    temp_raw_avi = output_mp4_path + ".raw.avi"
    writer = cv2.VideoWriter(temp_raw_avi, cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))

    ref_Y = ref_Cr = ref_Cb = None
    for _ in range(frames):
        f_type = raw_payload[offset:offset+1]
        offset += 1
        if f_type == b"I":
            ref_Y, offset = _decode_plane_dct(raw_payload, offset, (h, w), q_y)
            ref_Cr, offset = _decode_plane_dct(raw_payload, offset, (h // 2, w // 2), q_c)
            ref_Cb, offset = _decode_plane_dct(raw_payload, offset, (h // 2, w // 2), q_c)
        else:
            d_y, offset = _decode_plane_dct(raw_payload, offset, (h, w), q_y_delta)
            d_cr, offset = _decode_plane_dct(raw_payload, offset, (h // 2, w // 2), q_c_delta)
            d_cb, offset = _decode_plane_dct(raw_payload, offset, (h // 2, w // 2), q_c_delta)
            ref_Y = np.clip(ref_Y + d_y, -128.0, 127.0)
            ref_Cr = np.clip(ref_Cr + d_cr, -128.0, 127.0)
            ref_Cb = np.clip(ref_Cb + d_cb, -128.0, 127.0)

        cr_full = cv2.resize(ref_Cr, (w, h), interpolation=cv2.INTER_CUBIC)
        cb_full = cv2.resize(ref_Cb, (w, h), interpolation=cv2.INTER_CUBIC)
        bgr = cv2.cvtColor(np.clip(np.stack([ref_Y, cr_full, cb_full], axis=-1) + 128.0, 0, 255).astype(np.uint8), cv2.COLOR_YCrCb2BGR)
        writer.write(bgr)
    writer.release()

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    if has_audio and os.path.exists(temp_wav):
        cmd_mux = [ffmpeg_exe, "-y", "-i", temp_raw_avi, "-i", temp_wav, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", output_mp4_path]
        subprocess.run(cmd_mux, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        os.remove(temp_wav)
    else:
        cmd_mux = [ffmpeg_exe, "-y", "-i", temp_raw_avi, "-c:v", "libx264", "-pix_fmt", "yuv420p", output_mp4_path]
        subprocess.run(cmd_mux, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

    if os.path.exists(temp_raw_avi):
        os.remove(temp_raw_avi)


def evaluate_image_metrics(orig_path, rom_path, rec_path, comp_bytes):
    orig = cv2.imread(orig_path)
    rec = cv2.imread(rec_path)
    orig_sz = os.path.getsize(orig_path)
    ratio = round(orig_sz / comp_bytes, 2) if comp_bytes > 0 else 1.0
    psnr_val = round(float(psnr_metric(orig, rec, data_range=255)), 2)
    ssim_val = round(float(ssim_metric(orig, rec, channel_axis=2, data_range=255)), 4)
    return {
        "original_kb": round(orig_sz / 1024, 2),
        "compressed_kb": round(comp_bytes / 1024, 2),
        "compression_ratio": f"{ratio}:1",
        "psnr_db": psnr_val,
        "ssim": ssim_val
    }