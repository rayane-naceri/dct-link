import os
import socket
import struct
import json
import base64
import traceback
import mimetypes
import time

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

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".aac", ".m4a", ".flac", ".ogg", ".opus", ".wma"}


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


def save_uploaded_file(uploaded_file):
    if not uploaded_file or not uploaded_file.filename:
        raise ValueError("Aucun fichier sélectionné.")
    safe_name = secure_filename(uploaded_file.filename)
    if not safe_name:
        raise ValueError("Nom de fichier invalide.")
    base, ext = os.path.splitext(safe_name)
    unique = f"{base}_{int(time.time() * 1000)}{ext}"
    saved_path = os.path.join(UPLOAD_DIR, unique)
    uploaded_file.save(saved_path)
    return unique, saved_path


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

        quality = max(1, min(100, int(request.form.get("quality", 75))))
        filename, saved_input_path = save_uploaded_file(request.files["file"])

        base_name, ext = os.path.splitext(filename)
        media_type = detect_media_type(filename)

        if media_type is None:
            return jsonify({
                "error": "Format non pris en charge. Formats acceptés : images, vidéos et fichiers audio."
            }), 415

        original_size = os.path.getsize(saved_input_path)

        if media_type == "image":
            rom_filename = f"{base_name}.rom"
            comp_path = os.path.join(TEMP_DIR, rom_filename)
            preview_path = os.path.join(TEMP_DIR, f"studio_preview_{base_name}.png")

            raw_bytes = compress_image_dct(saved_input_path, comp_path, quality=quality)
            decompress_image_dct(comp_path, preview_path)

            metrics = evaluate_image_metrics(saved_input_path, comp_path, preview_path, raw_bytes)
            sizes = size_metrics(original_size, os.path.getsize(comp_path))

            return jsonify({
                "status": "SUCCESS",
                "media_type": "image",
                "rom_filename": rom_filename,
                "download_url": f"/api/download-rom/{rom_filename}",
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

        if media_type == "video":
            rom_filename = f"{base_name}.rom"
            comp_path = os.path.join(TEMP_DIR, rom_filename)
            preview_mp4 = f"studio_preview_{base_name}.mp4"
            preview_path = os.path.join(TEMP_DIR, preview_mp4)

            vid_stats = compress_video_rom_native(saved_input_path, comp_path, quality=quality)
            decompress_video_rom_native(comp_path, preview_path)

            sizes = size_metrics(original_size, vid_stats["rom_bytes"])

            return jsonify({
                "status": "SUCCESS",
                "media_type": "video",
                "rom_filename": rom_filename,
                "download_url": f"/api/download-rom/{rom_filename}",
                "original_video_url": f"/api/media/original/{filename}",
                "compressed_video_url": f"/api/media/temp/{preview_mp4}",
                **sizes,
                "metrics": {
                    "codec": "Native ROM v2 (DCT 8×8 + Delta + MDCT)",
                    "psnr_db": vid_stats["psnr_db"],
                    "ssim": vid_stats["ssim"],
                    "audio_snr_db": vid_stats["audio_snr_db"],
                    "frames_count": vid_stats["frames_count"]
                }
            })

        if media_type == "audio":
            rom_filename = f"{base_name}.rom"
            comp_path = os.path.join(TEMP_DIR, rom_filename)
            preview_wav = f"studio_preview_{base_name}.wav"
            preview_path = os.path.join(TEMP_DIR, preview_wav)

            compressed_size, audio_snr = compress_audio_rom_native(saved_input_path, comp_path, quality=quality)
            decompress_audio_rom_native(comp_path, preview_path)
            sizes = size_metrics(original_size, compressed_size)

            return jsonify({
                "status": "SUCCESS",
                "media_type": "audio",
                "rom_filename": rom_filename,
                "download_url": f"/api/download-rom/{rom_filename}",
                "original_audio_url": f"/api/media/original/{filename}",
                "compressed_audio_url": f"/api/media/temp/{preview_wav}",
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


if __name__ == "__main__":
    print("Passerelle Flask (ROM v2.0 Native Codec) active sur http://localhost:8000")
    app.run(host="0.0.0.0", port=8000, debug=True)