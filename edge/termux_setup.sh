#!/data/data/com.termux/files/usr/bin/bash
set -e

echo "[1/4] Switching Termux mirror to Tsinghua TUNA..."
if [ -f "$PREFIX/etc/termux/mirrors/chinese_mainland/mirrors.tuna.tsinghua.edu.cn" ]; then
    ln -sf "$PREFIX/etc/termux/mirrors/chinese_mainland/mirrors.tuna.tsinghua.edu.cn" "$PREFIX/etc/termux/chosen_mirrors"
fi
echo "deb https://mirrors.tuna.tsinghua.edu.cn/termux/apt/termux-main stable main" > "$PREFIX/etc/apt/sources.list"
for f in "$PREFIX"/etc/apt/sources.list.d/*.list; do
    [ -f "$f" ] && sed -i 's|https://mirror\.textcord\.xyz/termux|https://mirrors.tuna.tsinghua.edu.cn/termux/apt|g' "$f" || true
done

echo "[2/4] Installing openssh, python, python-numpy, ffmpeg via apt-get..."
apt-get update -y
DEBIAN_FRONTEND=noninteractive apt-get install -y -o Dpkg::Options::="--force-confold" openssh python python-numpy ffmpeg

echo "[3/4] Trying optional opencv-python..."
DEBIAN_FRONTEND=noninteractive apt-get install -y -o Dpkg::Options::="--force-confold" opencv-python || echo "Using fast vectorized ffmpeg+numpy backend."

echo "[4/4] Authorizing project USB-SSH key and starting sshd..."
mkdir -p ~/.ssh ~/filming_robot_edge/bench ~/filming_robot_edge/runs
chmod 700 ~/.ssh
PUBKEY='ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIIXi+kq8SdDaAkJMqrUaokeVk/DUZ1hWfpAEtQ+LwayN 78773@cycy'
touch ~/.ssh/authorized_keys
grep -qxF "$PUBKEY" ~/.ssh/authorized_keys || echo "$PUBKEY" >> ~/.ssh/authorized_keys
chmod 600 ~/.ssh/authorized_keys

pkill sshd 2>/dev/null || true
sshd
echo "READY! Termux sshd is running on port 8022."
