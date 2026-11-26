#!/usr/bin/env bash
# Install the systemd *user* service and desktop entry for the current user.
# No sudo: everything is user-scoped.
set -euo pipefail
cd "$(dirname "$0")/.."

USER_UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
APP_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
BIN_DIR="$HOME/.local/bin"

mkdir -p "$USER_UNIT_DIR" "$APP_DIR" "$BIN_DIR"

# Make `recall` available on PATH for the service unit.
RECALL_BIN="$(command -v recall || true)"
if [[ -z "$RECALL_BIN" ]]; then
  cat > "$BIN_DIR/recall" <<EOF
#!/usr/bin/env bash
exec uv --project "$(pwd)" run recall "\$@"
EOF
  chmod +x "$BIN_DIR/recall"
  echo "created $BIN_DIR/recall wrapper (ensure ~/.local/bin is on PATH)"
fi

install -m 0644 packaging/recall.service "$USER_UNIT_DIR/recall.service"
install -m 0644 packaging/recall.desktop "$APP_DIR/recall.desktop"

systemctl --user daemon-reload
cat <<'EOF'
Installed recall.service and recall.desktop.

Enable capture at login:
  systemctl --user enable --now recall.service

Disable / remove:
  systemctl --user disable --now recall.service
  rm -f ~/.config/systemd/user/recall.service ~/.local/share/applications/recall.desktop
EOF
