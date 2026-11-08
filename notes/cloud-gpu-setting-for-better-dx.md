# A tiny Cloud GPU SSH Setup for Better DX

Cloud GPU providers give each new instance a different hostname and port. Updating
my SSH config manually every time got tedious, so I came up with a small `gpu-set`
command that asks the provider CLI for the current connection details and updates
a stable SSH alias. Vast.ai exposes this through `vastai ssh-url`, while RunPod
provides `runpodctl ssh info`.
<sup><a href="#reference-3">[3]</a></sup><sup><a href="#reference-5">[5]</a></sup>

The normal workflow is:

```console
$ vastai show instances
$ gpu-set vastai 12345678
Updated vastai: root@203.0.113.10:12345
$ ssh vastai
```

For RunPod, pass the pod ID instead. The same alias also works with VS Code and
`rsync`. The setup supports **zsh, Bash, and Fish** on macOS and Linux, and it
retains a clipboard fallback if I happen to create an instance in the web UI.

## Prerequisites

- OpenSSH
- An SSH key registered with Vast.ai or RunPod
- Python 3, used to parse the provider CLI's structured output
- The Vast.ai CLI, the RunPod CLI, or both
- For the optional clipboard fallback: `pbpaste` on macOS, or
  `wl-paste`/`xclip` on Linux
- The VS Code `code` command and Remote - SSH extension if you want to use
  `gpu-code`

See the provider guides if you have not configured an SSH key yet: Vast.ai
<sup><a href="#reference-1">[1]</a></sup> or RunPod
<sup><a href="#reference-2">[2]</a></sup>.

### Install and authenticate the provider CLIs

For Vast.ai:

```sh
python3 -m pip install --upgrade vastai
vastai set api-key YOUR_API_KEY
vastai show user
```

For RunPod on macOS:

```sh
brew install runpod/runpodctl/runpodctl
runpodctl doctor
```

See the RunPod CLI installation guide for Linux, Windows, and Conda options.
<sup><a href="#reference-4">[4]</a></sup> Treat API keys like passwords, never
commit them, and prefer a least-privilege key when the provider supports one.

## 1. Add stable SSH aliases

Add these lines near the top of `~/.ssh/config`:

```sshconfig
Include ~/.ssh/runpod_config
Include ~/.ssh/vastai_config
```

Create `~/.ssh/vastai_config`:

```sshconfig
Host vastai
  HostName placeholder.invalid
  User root
  Port 22
  IdentityFile ~/.ssh/id_ed25519
  ServerAliveInterval 30
```

Create `~/.ssh/runpod_config` with the same structure:

```sshconfig
Host runpod
  HostName placeholder.invalid
  User root
  Port 22
  IdentityFile ~/.ssh/id_ed25519
  ServerAliveInterval 30
```

The placeholder values are intentional: unlike blank `HostName` and `Port`
directives, they keep the SSH config valid before the first update.

If you regularly forward a service such as Jupyter, add this inside either
`Host` block:

```sshconfig
  LocalForward 8080 localhost:8080
```

## 2. Install `gpu-set`

Create the local bin directory first:

```sh
mkdir -p ~/.local/bin
```

Create `~/.local/bin/gpu-set`:

```sh
#!/bin/sh

set -eu
umask 077

usage() {
  cat <<'EOF'
Usage:
  gpu-set vastai <instance-id>
  gpu-set runpod <pod-id>
  gpu-set <vastai|runpod> --clipboard

Fetch an SSH command through the provider CLI, or parse one from the clipboard.
Then update HostName, User, Port, and IdentityFile in the provider's SSH config.
EOF
}

provider="${1:-}"
source_arg="${2:-}"

case "$provider" in
  vastai|runpod) ;;
  -h|--help|"") usage; exit 0 ;;
  *) printf 'Unknown provider: %s\n' "$provider" >&2; usage >&2; exit 1 ;;
esac

if [ -z "$source_arg" ]; then
  printf 'An instance/pod ID or --clipboard is required.\n' >&2
  usage >&2
  exit 1
fi

config_file="$HOME/.ssh/${provider}_config"

if [ ! -f "$config_file" ]; then
  printf 'Configuration file not found: %s\n' "$config_file" >&2
  exit 1
fi

if [ "$source_arg" = "--clipboard" ]; then
  if command -v pbpaste >/dev/null 2>&1; then
    ssh_command=$(pbpaste)
  elif command -v wl-paste >/dev/null 2>&1; then
    ssh_command=$(wl-paste --no-newline)
  elif command -v xclip >/dev/null 2>&1; then
    ssh_command=$(xclip -selection clipboard -o)
  else
    printf 'Install pbpaste, wl-paste, or xclip to read the clipboard.\n' >&2
    exit 1
  fi
elif [ "$provider" = "vastai" ]; then
  if ! command -v vastai >/dev/null 2>&1; then
    printf 'vastai CLI not found. Install it or use --clipboard.\n' >&2
    exit 1
  fi

  ssh_url=$(vastai ssh-url "$source_arg")
  ssh_command=$(printf '%s\n' "$ssh_url" | python3 -c '
import sys
from urllib.parse import urlsplit

url = urlsplit(sys.stdin.read().strip())
if url.scheme != "ssh" or not url.hostname:
    raise SystemExit("vastai returned an invalid SSH URL")
user = url.username or "root"
port = url.port or 22
print(f"ssh {user}@{url.hostname} -p {port}")
')
else
  if ! command -v runpodctl >/dev/null 2>&1; then
    printf 'runpodctl not found. Install it or use --clipboard.\n' >&2
    exit 1
  fi

  ssh_info=$(runpodctl ssh info "$source_arg")
  ssh_command=$(printf '%s\n' "$ssh_info" | python3 -c '
import json
import sys

data = json.load(sys.stdin)
command = data.get("sshCommand")
if not command:
    raise SystemExit("runpodctl did not return sshCommand")
print(command)
')
fi

destination=$(printf '%s\n' "$ssh_command" | awk '
  {
    for (i = 1; i <= NF; i++) {
      if ($i ~ /^[^[:space:]@]+@[^[:space:]@]+$/) {
        print $i
        exit
      }
    }
  }
')

port=$(printf '%s\n' "$ssh_command" | awk '
  {
    for (i = 1; i < NF; i++) {
      if ($i == "-p") {
        print $(i + 1)
        exit
      }
    }
  }
')

identity_file=$(printf '%s\n' "$ssh_command" | awk '
  {
    for (i = 1; i < NF; i++) {
      if ($i == "-i") {
        print $(i + 1)
        exit
      }
    }
  }
')

port=${port:-22}

case "$port" in
  ''|*[!0-9]*)
    printf 'Invalid port in SSH command: %s\n' "$ssh_command" >&2
    exit 1
    ;;
esac

if [ "$port" -lt 1 ] || [ "$port" -gt 65535 ]; then
  printf 'Port is outside the valid range: %s\n' "$port" >&2
  exit 1
fi

case "$destination" in
  *@*) ;;
  *)
    printf 'No user@host destination found in SSH command: %s\n' \
      "$ssh_command" >&2
    exit 1
    ;;
esac

user=${destination%@*}
host=${destination#*@}
temp_file=$(mktemp "${TMPDIR:-/tmp}/gpu-set.XXXXXX")
trap 'rm -f "$temp_file"' EXIT HUP INT TERM

awk \
  -v host="$host" \
  -v user="$user" \
  -v port="$port" \
  -v identity_file="$identity_file" '
  $1 == "HostName" { print "  HostName " host; next }
  $1 == "User" { print "  User " user; next }
  $1 == "Port" { print "  Port " port; next }
  $1 == "IdentityFile" && identity_file != "" {
    print "  IdentityFile " identity_file
    next
  }
  { print }
' "$config_file" > "$temp_file"

if ! ssh -G -F "$temp_file" "$provider" >/dev/null 2>&1; then
  printf 'Refusing to install an invalid SSH configuration.\n' >&2
  exit 1
fi

mv "$temp_file" "$config_file"
trap - EXIT HUP INT TERM

printf 'Updated %s: %s@%s:%s\n' "$provider" "$user" "$host" "$port"
```

Make it executable:

```sh
chmod +x ~/.local/bin/gpu-set
```

## 3. Add `~/.local/bin` to your shell

For **zsh**, add this to `~/.zshrc`:

```zsh
export PATH="$HOME/.local/bin:$PATH"
```

For **Bash**, add it to `~/.bashrc` (or `~/.bash_profile` on older macOS
setups):

```bash
export PATH="$HOME/.local/bin:$PATH"
```

For **Fish**, add this to `~/.config/fish/config.fish`:

```fish
fish_add_path ~/.local/bin
```

Open a new terminal, or reload the relevant config:

```sh
source ~/.zshrc   # zsh
source ~/.bashrc  # Bash
```

Fish users can run `source ~/.config/fish/config.fish`.

## 4. Optional: add `gpu-code`

Create `~/.local/bin/gpu-code`:

```sh
#!/bin/sh

set -eu

provider="${1:-}"
remote_path="${2:-/workspace}"

case "$provider" in
  vastai|runpod) ;;
  *)
    printf 'Usage: gpu-code <vastai|runpod> [remote-path]\n' >&2
    exit 1
    ;;
esac

exec code --remote "ssh-remote+$provider" "$remote_path"
```

Then make it executable:

```sh
chmod +x ~/.local/bin/gpu-code
```

## Usage

List the running instances and copy the relevant ID:

```sh
vastai show instances
runpodctl pod list
```

Update the stable alias:

```console
$ gpu-set vastai 12345678
Updated vastai: root@203.0.113.10:12345

$ gpu-set runpod abc123xyz
Updated runpod: root@203.0.113.20:23456
```

If I created an instance in the web UI and already have its connection command
on my clipboard, I can skip looking up the ID:

```console
$ gpu-set runpod --clipboard
Updated runpod: root@203.0.113.20:23456
```

For RunPod, use **SSH over exposed TCP** if you want file transfer; its
proxy-based basic SSH connection does not support SCP/SFTP.
<sup><a href="#reference-2">[2]</a></sup>

You can now use the alias everywhere:

```sh
# Connect
ssh runpod

# Open the remote workspace in VS Code
gpu-code runpod /workspace

# Download a project
rsync -avhP runpod:/workspace/code/ ./

# Upload a project
rsync -avhP ./ runpod:/workspace/code/
```

Run `gpu-set --help` at any time for a reminder.

## Limitations

- The parser expects the provider's usual `ssh user@host -p PORT -i KEY` shape.
  It does not attempt to understand every valid OpenSSH option.
- CLI mode requires an authenticated provider CLI and an instance or pod ID.
  Clipboard mode remains available when that is more convenient.
- The aliases are intentionally limited to `vastai` and `runpod`. Add another
  provider to the `case` statements and create its matching config file if
  needed.
- A fixed `LocalForward` can fail when that local port is already occupied, so
  it is optional rather than part of the default config.

## References

1. <a id="reference-1"></a>[Vast.ai: SSH Connection](https://docs.vast.ai/guides/instances/connect/ssh)
2. <a id="reference-2"></a>[RunPod: Connect to a Pod with SSH](https://docs.runpod.io/pods/configuration/use-ssh)
3. <a id="reference-3"></a>[Vast.ai CLI: `vastai ssh-url`](https://docs.vast.ai/cli/reference/ssh-url)
4. <a id="reference-4"></a>[RunPod CLI: Installation and setup](https://docs.runpod.io/runpodctl/overview)
5. <a id="reference-5"></a>[RunPod: `runpodctl ssh info` example](https://docs.runpod.io/get-started)
