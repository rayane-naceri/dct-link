import os
import socket
import struct
import json
from dct_engine import (
    compress_image_dct,
    decompress_image_dct,
    compress_video_ffmpeg,
    evaluate_image_metrics
)

TEMP_DIR = "sender_temp"
os.makedirs(TEMP_DIR, exist_ok=True)

def send_media_file(file_path, receiver_ip="127.0.0.1", port=5000, quality=40):
    if not os.path.exists(file_path):
        print(f"❌ Erreur : Le fichier '{file_path}' est introuvable.")
        return None

    filename = os.path.basename(file_path)
    ext = os.path.splitext(filename)[1].lower()
    is_video = ext in [".mp4", ".avi", ".mov", ".mkv"]

    print(f"\n⚙️  [SENDER] Compression locale de '{filename}' en cours...")

    if not is_video:
        base_name = os.path.splitext(filename)[0]
        # ضغط الصورة وحفظها بصيغتك الخاصة .rom
        comp_path = os.path.join(TEMP_DIR, f"{base_name}.rom")
        preview_rec = os.path.join(TEMP_DIR, f"preview_{base_name}.png")

        raw_bytes = compress_image_dct(file_path, comp_path, quality=quality)
        decompress_image_dct(comp_path, preview_rec)
        metrics = evaluate_image_metrics(file_path, comp_path, preview_rec, raw_bytes)
        file_type = "image"
    else:
        # ضغط الفيديو باستخدام FFmpeg
        comp_path = os.path.join(TEMP_DIR, f"comp_{filename}")
        orig_sz, comp_sz = compress_video_ffmpeg(file_path, comp_path, crf=28)
        ratio = round(orig_sz / comp_sz, 2) if comp_sz > 0 else 1.0
        metrics = {
            "original_kb": round(orig_sz / 1024, 2),
            "compressed_kb": round(comp_sz / 1024, 2),
            "compression_ratio": f"{ratio}:1"
        }
        file_type = "video"

    compressed_size = os.path.getsize(comp_path)
    metadata = {
        "filename": filename,
        "type": file_type,
        "compressed_size": compressed_size,
        "metrics": metrics
    }
    header_bytes = json.dumps(metadata).encode("utf-8")

    # الاتصال بالمستقبل عبر TCP/IP Sockets
    print(f"🚀 Connexion au Récepteur ({receiver_ip}:{port})...")
    client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    client.connect((receiver_ip, port))

    # إرسال الترويسة ثم البيانات المضغوطة على شكل حزم
    client.sendall(struct.pack(">I", len(header_bytes)))
    client.sendall(header_bytes)

    with open(comp_path, "rb") as f:
        while chunk := f.read(65536):
            client.sendall(chunk)

    # استقبال تأكيد الاستلام من المستقبل
    ack_data = json.loads(client.recv(1024).decode("utf-8"))
    client.close()

    print("=" * 60)
    print(f"🎉 TRANSMISSION RÉUSSIE vers {receiver_ip} !")
    print(f"• Fichier envoyé     : {filename}")
    print(f"• Temps de transfert : {ack_data['transfer_time_sec']} s")
    print(f"• Statistiques       : {metrics}")
    print("=" * 60)

    return {
        "filename": filename,
        "type": file_type,
        "receiver_ip": receiver_ip,
        "transfer_time_sec": ack_data["transfer_time_sec"],
        "metrics": metrics,
        "saved_path": ack_data["saved_path"]
    }

if __name__ == "__main__":
    print("=== INTERFACE CONSOLE ÉMETTEUR (DCT LINK) ===")
    target_ip = input("Adresse IP du Récepteur (Entrée = 127.0.0.1) : ").strip() or "127.0.0.1"
    file_name = input("Nom du fichier à envoyer (Entrée = test.jpg) : ").strip() or "test.jpg"
    send_media_file(file_name, receiver_ip=target_ip, port=5000, quality=40)