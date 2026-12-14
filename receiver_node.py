import os
import socket
import struct
import json
import time

HOST = "0.0.0.0"
PORT = 5000
SAVE_DIR = "received_files"
os.makedirs(SAVE_DIR, exist_ok=True)

def recv_exact(conn, num_bytes):
    data = bytearray()
    while len(data) < num_bytes:
        packet = conn.recv(num_bytes - len(data))
        if not packet:
            return None
        data.extend(packet)
    return bytes(data)

def start_receiver():
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((HOST, PORT))
    server.listen(5)

    print("=" * 60)
    print(f"[RECEIVER] Noeud DCT LINK pret sur 127.0.0.1:{PORT}")
    print("=" * 60)

    while True:
        conn, addr = server.accept()
        start_time = time.time()

        header_len_bytes = recv_exact(conn, 4)
        if not header_len_bytes:
            conn.close()
            continue

        header_len = struct.unpack(">I", header_len_bytes)[0]
        metadata = json.loads(recv_exact(conn, header_len).decode("utf-8"))

        filename = metadata["filename"]
        file_size = metadata["compressed_size"]
        base_name = os.path.splitext(filename)[0]

        final_name = f"{base_name}.rom"
        final_path = os.path.join(SAVE_DIR, final_name)

        received_bytes = 0
        with open(final_path, "wb") as f:
            while received_bytes < file_size:
                chunk = conn.recv(min(65536, file_size - received_bytes))
                if not chunk:
                    break
                f.write(chunk)
                received_bytes += len(chunk)

        transfer_time = round(time.time() - start_time, 4)
        print(f"Paquet .ROM enregistre : {final_path} ({round(file_size/1024, 2)} KB)")

        ack = json.dumps({
            "status": "OK",
            "transfer_time_sec": transfer_time,
            "saved_path": final_path
        }).encode("utf-8")
        conn.sendall(ack)
        conn.close()

if __name__ == "__main__":
    start_receiver()
