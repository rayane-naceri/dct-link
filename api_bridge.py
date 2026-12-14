import os
import socket
import struct
import json
import base64
import traceback
import mimetypes

import cv2
from werkzeug.utils import secure_filename
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS

from dct_engine import (
    compress_image_dct,
    decompress_image_dct,
    evaluate_image_metrics,
    compress_video_rom_native,
    decompress_video_rom_native,
    compress_audio_rom_native,
    decompress_audio_rom_native
)

app = Flask(__name__)
CORS(app)

UPLOAD_DIR = "web_uploads"
TEMP_DIR = "sender_temp"
RECEIVED_DIR = "received_files"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(TEMP_DIR, exist_ok=True)
os.makedirs(RECEIVED_DIR, exist_ok=True)

# Extensions supported by the API
IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"
}
VIDEO_EXTENSIONS = {
    ".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"
}
AUDIO_EXTENSIONS = {
    ".mp3", ".wav", ".aac", ".m4a", ".flac", ".ogg", ".opus", ".wma"
}


def file_to_base64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def detect_media_type(filename):
    ext = os.path.splitext(filename)[1].lower()

    if ext in IMAGE_EXTENSIONS:
        return "image"
    if ext in VIDEO_EXTENSIONS:
        return "video"
    if ext in AUDIO_EXTENSIONS:
        return "audio"

    return None


def get_format_sizes_and_previews(image_path, rom_path):
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Impossible de lire l'image originale.")

    ok_jpg, jpg_buf = cv2.imencode(
        ".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85]
    )
    ok_jpeg, jpeg_buf = cv2.imencode(
        ".jpeg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 75]
    )

    if not ok_jpg or not ok_jpeg:
        raise ValueError("Impossible de créer les aperçus JPG/JPEG.")

    temp_view_path = os.path.join(TEMP_DIR, "web_view_rom.png")
    decompress_image_dct(rom_path, temp_view_path)

    return {
        "rom": {
            "label": "Format .ROM (DCT LINK)",
            "size_kb": round(os.path.getsize(rom_path) / 1024, 2),
            "preview_b64": (
                f"data:image/png;base64,{file_to_base64(temp_view_path)}"
            )
        },
        "jpg": {
            "label": "Format .JPG (Standard)",
            "size_kb": round(len(jpg_buf) / 1024, 2),
            "preview_b64": (
                "data:image/jpeg;base64,"
                + base64.b64encode(jpg_buf).decode("utf-8")
            )
        },
        "jpeg": {
            "label": "Format .JPEG (Web)",
            "size_kb": round(len(jpeg_buf) / 1024, 2),
            "preview_b64": (
                "data:image/jpeg;base64,"
                + base64.b64encode(jpeg_buf).decode("utf-8")
            )
        }
    }


def save_uploaded_file(uploaded_file):
    if not uploaded_file or not uploaded_file.filename:
        raise ValueError("Aucun fichier sélectionné.")

    safe_name = secure_filename(uploaded_file.filename)
    if not safe_name:
        raise ValueError("Nom de fichier invalide.")

    saved_path = os.path.join(UPLOAD_DIR, safe_name)
    uploaded_file.save(saved_path)
    return safe_name, saved_path


def size_metrics(original_size, compressed_size):
    original_kb = round(original_size / 1024, 2)
    compressed_kb = round(compressed_size / 1024, 2)

    reduction_pct = (
        max(0, round((1 - compressed_size / original_size) * 100, 1))
        if original_size > 0 else 0
    )
    ratio = (
        round(original_size / compressed_size, 2)
        if compressed_size > 0 else 1.0
    )

    return {
        "original_kb": original_kb,
        "rom_kb": compressed_kb,
        "compressed_kb": compressed_kb,
        "reduction_pct": reduction_pct,
        "compression_ratio": f"{ratio}:1"
    }


@app.route("/api/download-rom/<filename>")
def download_rom_file(filename):
    safe_name = os.path.basename(filename)
    file_path = os.path.join(TEMP_DIR, safe_name)

    if not os.path.isfile(file_path):
        return jsonify({"error": "Fichier introuvable"}), 404

    return send_file(file_path, as_attachment=True, download_name=safe_name)


@app.route("/api/media/<folder>/<filename>")
def serve_media(folder, filename):
    safe_name = os.path.basename(filename)

    folders = {
        "original": UPLOAD_DIR,
        "temp": TEMP_DIR,
        "received": RECEIVED_DIR
    }

    target_dir = folders.get(folder)
    if target_dir is None:
        return jsonify({"error": "Dossier invalide"}), 400

    file_path = os.path.join(target_dir, safe_name)
    if not os.path.isfile(file_path):
        return jsonify({"error": "Fichier introuvable"}), 404

    mimetype = mimetypes.guess_type(file_path)[0] or "application/octet-stream"
    return send_file(file_path, mimetype=mimetype)


@app.route("/api/studio-compress", methods=["POST"])
def studio_compress():
    try:
        if "file" not in request.files:
            return jsonify({"error": "Veuillez sélectionner un fichier"}), 400

        quality = max(0, min(100, int(request.form.get("quality", 40))))
        filename, saved_input_path = save_uploaded_file(request.files["file"])

        base_name, ext = os.path.splitext(filename)
        media_type = detect_media_type(filename)

        if media_type is None:
            return jsonify({
                "error": "Format non pris en charge. Formats acceptés : "
                         "images, vidéos et fichiers audio."
            }), 415

        original_size = os.path.getsize(saved_input_path)

        # 1. IMAGE: Native ROM v2 (YCrCb 4:2:0 + DCT 8x8 + ZigZag + RLE)
        if media_type == "image":
            rom_filename = f"{base_name}.rom"
            comp_path = os.path.join(TEMP_DIR, rom_filename)
            preview_path = os.path.join(
                TEMP_DIR, f"studio_preview_{base_name}.png"
            )

            raw_bytes = compress_image_dct(
                saved_input_path, comp_path, quality=quality
            )
            decompress_image_dct(comp_path, preview_path)

            metrics = evaluate_image_metrics(
                saved_input_path, comp_path, preview_path, raw_bytes
            )

            sizes = size_metrics(original_size, os.path.getsize(comp_path))

            return jsonify({
                "status": "SUCCESS",
                "media_type": "image",
                "rom_filename": rom_filename,
                "download_url": f"http://localhost:8000/api/download-rom/{rom_filename}",
                "original_b64": (
                    f"data:image/{ext.lstrip('.')};base64,"
                    f"{file_to_base64(saved_input_path)}"
                ),
                "compressed_b64": (
                    f"data:image/png;base64,{file_to_base64(preview_path)}"
                ),
                **sizes,
                "metrics": metrics
            })

        # 2. VIDEO: Native ROM v2 (DCT 8x8 + Delta P-Frames + MDCT Audio)
        if media_type == "video":
            rom_filename = f"{base_name}.rom"
            comp_path = os.path.join(TEMP_DIR, rom_filename)
            preview_mp4 = f"studio_preview_{base_name}.mp4"
            preview_path = os.path.join(TEMP_DIR, preview_mp4)

            vid_stats = compress_video_rom_native(
                saved_input_path, comp_path, quality=quality
            )
            decompress_video_rom_native(comp_path, preview_path)

            sizes = size_metrics(original_size, vid_stats["rom_bytes"])

            return jsonify({
                "status": "SUCCESS",
                "media_type": "video",
                "rom_filename": rom_filename,
                "download_url": f"http://localhost:8000/api/download-rom/{rom_filename}",
                "original_video_url": f"http://localhost:8000/api/media/original/{filename}",
                "compressed_video_url": f"http://localhost:8000/api/media/temp/{preview_mp4}",
                **sizes,
                "metrics": {
                    "codec": "Native ROM v2 (DCT 8×8 + Delta + MDCT)",
                    "psnr_db": vid_stats["psnr_db"],
                    "ssim": vid_stats["ssim"],
                    "audio_snr_db": vid_stats["audio_snr_db"],
                    "frames_count": vid_stats["frames_count"]
                }
            })

        # 3. AUDIO: Native ROM v2 (MDCT + Perceptual Quantization + RLE)
        if media_type == "audio":
            rom_filename = f"{base_name}.rom"
            comp_path = os.path.join(TEMP_DIR, rom_filename)
            preview_wav = f"studio_preview_{base_name}.wav"
            preview_path = os.path.join(TEMP_DIR, preview_wav)

            compressed_size, audio_snr = compress_audio_rom_native(
                saved_input_path, comp_path, quality=quality
            )
            decompress_audio_rom_native(comp_path, preview_path)
            sizes = size_metrics(original_size, compressed_size)

            return jsonify({
                "status": "SUCCESS",
                "media_type": "audio",
                "rom_filename": rom_filename,
                "download_url": f"http://localhost:8000/api/download-rom/{rom_filename}",
                "original_audio_url": f"http://localhost:8000/api/media/original/{filename}",
                "compressed_audio_url": f"http://localhost:8000/api/media/temp/{preview_wav}",
                **sizes,
                "metrics": {
                    "codec": "Native ROM v2 (MDCT + TDAC)",
                    "container": ".ROM",
                    "audio_snr_db": audio_snr
                }
            })

    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"Erreur de traitement : {str(e)}"}), 500


@app.route("/api/transmit", methods=["POST"])
def transmit():
    client = None

    try:
        if "file" not in request.files:
            return jsonify({"error": "Aucun fichier sélectionné"}), 400

        target_ip = request.form.get("target_ip", "127.0.0.1").strip()
        quality = max(0, min(100, int(request.form.get("quality", 40))))

        filename, saved_input_path = save_uploaded_file(request.files["file"])
        base_name, ext = os.path.splitext(filename)
        media_type = detect_media_type(filename)

        if media_type is None:
            return jsonify({"error": "Format de fichier non pris en charge."}), 415

        metrics = {}
        transmitted_filename = f"{base_name}.rom"
        comp_path = os.path.join(TEMP_DIR, transmitted_filename)

        if media_type == "image":
            preview_path = os.path.join(TEMP_DIR, f"preview_{base_name}.png")
            raw_bytes = compress_image_dct(
                saved_input_path, comp_path, quality=quality
            )
            decompress_image_dct(comp_path, preview_path)
            metrics = evaluate_image_metrics(
                saved_input_path, comp_path, preview_path, raw_bytes
            )

        elif media_type == "video":
            vid_stats = compress_video_rom_native(
                saved_input_path, comp_path, quality=quality
            )
            metrics = {
                **size_metrics(os.path.getsize(saved_input_path), vid_stats["rom_bytes"]),
                "codec": "Native ROM v2 (DCT 8×8 + Delta + MDCT)",
                "psnr_db": vid_stats["psnr_db"],
                "ssim": vid_stats["ssim"],
                "audio_snr_db": vid_stats["audio_snr_db"]
            }

        else:  # audio
            compressed_size, audio_snr = compress_audio_rom_native(
                saved_input_path, comp_path, quality=quality
            )
            metrics = {
                **size_metrics(os.path.getsize(saved_input_path), compressed_size),
                "codec": "Native ROM v2 (MDCT + TDAC)",
                "container": ".ROM",
                "audio_snr_db": audio_snr
            }

        compressed_size = os.path.getsize(comp_path)

        metadata = {
            "filename": filename,
            "compressed_filename": transmitted_filename,
            "type": media_type,
            "format": "rom",
            "compressed_size": compressed_size,
            "metrics": metrics
        }
        header_bytes = json.dumps(metadata).encode("utf-8")

        client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        client.settimeout(30)
        client.connect((target_ip, 5000))

        client.sendall(struct.pack(">I", len(header_bytes)))
        client.sendall(header_bytes)

        with open(comp_path, "rb") as f:
            while True:
                chunk = f.read(65536)
                if not chunk:
                    break
                client.sendall(chunk)

        ack_data = json.loads(client.recv(4096).decode("utf-8"))
        client.close()
        client = None

        rom_saved_path = ack_data.get("saved_path", "")
        rom_basename = os.path.basename(rom_saved_path) if rom_saved_path else ""

        comparison = {}
        video_comparison = {}
        audio_comparison = {}

        if media_type == "image" and rom_saved_path and os.path.exists(rom_saved_path):
            comparison = get_format_sizes_and_previews(
                saved_input_path, rom_saved_path
            )

        elif media_type == "video":
            dec_vid_name = f"net_preview_{base_name}.mp4"
            dec_vid_path = os.path.join(TEMP_DIR, dec_vid_name)
            decompress_video_rom_native(comp_path, dec_vid_path)
            video_comparison = {
                "original_url": f"http://localhost:8000/api/media/original/{filename}",
                "original_kb": metrics["original_kb"],
                "rom_url": f"http://localhost:8000/api/media/temp/{dec_vid_name}",
                "rom_kb": metrics["compressed_kb"],
                "rom_filename": rom_basename or transmitted_filename
            }

        elif media_type == "audio":
            dec_aud_name = f"net_preview_{base_name}.wav"
            dec_aud_path = os.path.join(TEMP_DIR, dec_aud_name)
            decompress_audio_rom_native(comp_path, dec_aud_path)
            audio_comparison = {
                "original_url": f"http://localhost:8000/api/media/original/{filename}",
                "original_kb": metrics["original_kb"],
                "compressed_url": f"http://localhost:8000/api/media/temp/{dec_aud_name}",
                "compressed_kb": metrics["compressed_kb"],
                "compressed_filename": rom_basename or transmitted_filename,
                "codec": metrics["codec"],
                "audio_snr_db": metrics["audio_snr_db"]
            }

        return jsonify({
            "status": "SUCCESS",
            "file_type": media_type,
            "filename": filename,
            "compressed_filename": transmitted_filename,
            "rom_filename": rom_basename or transmitted_filename,
            "transfer_time_sec": ack_data.get("transfer_time_sec"),
            "metrics": metrics,
            "comparison": comparison,
            "video_comparison": video_comparison,
            "audio_comparison": audio_comparison
        })

    except ConnectionRefusedError:
        return jsonify({
            "error": (
                "Le serveur Récepteur (receiver_node.py) n'est pas lancé "
                "sur le port 5000 !"
            )
        }), 500

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"Erreur technique : {str(e)}"}), 500

    finally:
        if client is not None:
            try:
                client.close()
            except OSError:
                pass


if __name__ == "__main__":
    print("Passerelle Flask (ROM v2.0 Native Codec) active sur http://localhost:8000")
    app.run(host="0.0.0.0", port=8000, debug=True)