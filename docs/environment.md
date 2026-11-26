# Environment Verification

Recorded on the development host on 2026-11-26T14:35:48+08:00.

```text
$ uname -a
Linux recall-dev-host 7.0.0-38-generic #38~24.04.4-Ubuntu SMP PREEMPT_DYNAMIC Mon Sep 14 16:37:11 UTC 2 x86_64 x86_64 x86_64 GNU/Linux

$ cat /etc/os-release
PRETTY_NAME="Ubuntu 24.04.4 LTS"
NAME="Ubuntu"
VERSION_ID="24.04"
VERSION="24.04.4 LTS (Noble Numbat)"
VERSION_CODENAME=noble
ID=ubuntu
ID_LIKE=debian
HOME_URL="https://www.ubuntu.com/"
SUPPORT_URL="https://help.ubuntu.com/"
BUG_REPORT_URL="https://bugs.launchpad.net/ubuntu/"
PRIVACY_POLICY_URL="https://www.ubuntu.com/legal/terms-and-policies/privacy-policy"
UBUNTU_CODENAME=noble
LOGO=ubuntu-logo

$ lspci -nn | grep -Ei "VGA|Display"
c5:00.0 Display controller [0380]: Advanced Micro Devices, Inc. [AMD/ATI] Device [1002:1586] (rev c1)

$ rocminfo (gfx summary)
Runtime Version:         1.18
  Marketing Name:          AMD RYZEN AI MAX+ 395 w/ Radeon 8060S
  Name:                    gfx1151                            
  Marketing Name:          AMD Radeon Graphics                
      Name:                    amdgcn-amd-amdhsa--gfx1151         
      Name:                    amdgcn-amd-amdhsa--gfx11-generic   
  Marketing Name:          RyzenAI-npu5                       

$ amd-smi version
AMDSMI Tool: 26.2.2+e1a6bc5663 | AMDSMI Library version: 26.2.2 | ROCm version: 7.2.1 | amdgpu version: Linuxversion7.0.0-38-generic(buildd@lcy02-amd64-063)(x86_64-linux-gnu-gcc-13(Ubuntu13.3.0-6ubuntu2~24.04.1)13.3.0,GNUld(GNUBinutilsforUbuntu)2.42)#38~24.04.4-UbuntuSMPPREEMPT_DYNAMICMonSep1416:37:11UTC2 | hsmp version: N/A

$ ls -l /dev/kfd /dev/dri
crw-rw---- 1 root render 510, 0 Oct 16 18:13 /dev/kfd

/dev/dri:
total 0
drwxr-xr-x  2 root root         80 Oct 16 18:13 by-path
crw-rw----+ 1 root video  226,   1 Nov 19 12:59 card1
crw-rw----+ 1 root render 226, 128 Oct 16 18:13 renderD128

$ echo $XDG_SESSION_TYPE $XDG_CURRENT_DESKTOP $DISPLAY $WAYLAND_DISPLAY
wayland | ubuntu:GNOME | DISPLAY=:0 | WAYLAND_DISPLAY=wayland-0

$ python3 --version; uv --version
Python 3.12.3
uv 0.12.3 (x86_64-unknown-linux-gnu)

$ df -h / /mnt/ai-workspace
Filesystem      Size  Used Avail Use% Mounted on
/dev/nvme0n1p2  183G  142G   32G  83% /
/dev/nvme0n1p6  572G  363G  181G  67% /mnt/ai-workspace
```

## Conclusions

| Item | Value / status |
| --- | --- |
| GPU | AMD Radeon 8060S (Ryzen AI MAX+ 395, Strix Halo APU), `gfx1151` |
| ROCm runtime | 7.2.1 (amdgpu 7.0.0-38 kernel driver) |
| Device access | `/dev/kfd` + `/dev/dri/renderD128` present; user in `video`/`render` groups |
| Desktop | GNOME on Wayland (`XDG_SESSION_TYPE=wayland`), XWayland available at `DISPLAY=:0` |
| Capture observation | X11/mss sees the XWayland root only and returns black frames; the portal backend is required on this session |
| vLLM ROCm | container `vllm-triton-base:20261019` (vLLM 0.32.1rc1.dev, torch 2.12+rocm10.0, gfx1151 build) |
| Model weights | `Qwen/Qwen3-VL-Embedding-2B` (4.26 GB) on `/mnt/ai_toolpartition/recall-embedding/models`, downloaded via ModelScope |
| Real inference | **PASS** — 2048-d text/image/joint embeddings, cross-modal smoke test |

`server/check_rocm.sh` reports device prerequisites PASS. Real inference was then
verified with the locally available ROCm vLLM image and ModelScope weights: the
2B model loads in 4.27 GiB, serves 2048-dimensional normalized embeddings, and
passes text, image, joint and cross-modal checks. Deployment details and the
reproduction command are in `server/README.md`.
