import os


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def checkpoint_root() -> str:
    return os.path.expanduser(
        os.environ.get("AERO3R_CHECKPOINTS_DIR") or os.path.join(REPO_ROOT, "checkpoints")
    )


CHECKPOINT_ROOT = checkpoint_root()

# Official Hugging Face Hub repositories for DINOv3 and all supported geometry backbones.
OFFICIAL_HF_REPOS = {
    "dinov3": "facebook/dinov3-vitl16-pretrain-lvd1689m",
    "vggt_omega": "facebook/VGGT-Omega",
    "vggt": "facebook/VGGT-1B",
    "pi3": "yyfz233/Pi3",
    "pi3x": "yyfz233/Pi3X",
    "mapanything": "facebook/map-anything",
    "da3": "depth-anything/DA3-LARGE",
}
VGGT_OMEGA_FILENAME = "vggt_omega_1b_512.pt"


def resolve_env_var(*names: str, default: str | None = None) -> str | None:
    """Return the first non-empty environment variable among ``names``."""
    for name in names:
        val = os.environ.get(name)
        if val:
            return val
    return default


def resolve_dinov3_source(explicit: str | None = None) -> str:
    """Resolve DINOv3 ViT-L/16 weights from an explicit path, local checkpoints, or HF Hub."""
    if explicit:
        return explicit
    env_source = resolve_env_var(
        "AERO3R_DINOV3_CKPT",
        "DINO_DIR",
        "CHUNK_DINO_DIR",
        "GEOVGGT_DINOV3_CKPT",
    )
    if env_source:
        return env_source
    ckpt_root = checkpoint_root()
    local_candidates = (
        os.path.join(ckpt_root, "dinov3"),
        os.path.join(ckpt_root, "dinov3-vitl16-pretrain-lvd1689m"),
        os.path.join(ckpt_root, "facebook", "dinov3-vitl16-pretrain-lvd1689m"),
        # Backward-compatible local layout if weights were downloaded via ModelScope.
        os.path.join(
            ckpt_root,
            "modelscope",
            "hub",
            "models",
            "facebook",
            "dinov3-vitl16-pretrain-lvd1689m",
        ),
    )
    for candidate in local_candidates:
        if os.path.isdir(candidate):
            return candidate
    return OFFICIAL_HF_REPOS["dinov3"]


def resolve_hf_backbone_source(
    env_names: tuple[str, ...],
    local_subdir: str,
    official_repo: str,
) -> tuple[str, bool]:
    """Return ``(source, local_files_only)`` for a Hugging Face ``from_pretrained`` backbone."""
    env_source = resolve_env_var(*env_names)
    if env_source:
        if os.path.isdir(env_source):
            return env_source, True
        return env_source, False
    local_dir = os.path.join(checkpoint_root(), local_subdir)
    if os.path.isdir(local_dir):
        return local_dir, True
    return official_repo, False


def resolve_vggt_omega_source() -> str:
    """Return the local file or Hub ID without downloading anything."""
    env_source = resolve_env_var("AERO3R_VGGT_OMEGA_CKPT", "VGGT_OMEGA_CKPT")
    if env_source:
        if os.path.isfile(env_source):
            return env_source
        if os.path.isdir(env_source):
            for fname in (VGGT_OMEGA_FILENAME, "model.pt"):
                candidate = os.path.join(env_source, fname)
                if os.path.isfile(candidate):
                    return candidate
            raise FileNotFoundError(
                f"No VGGT-Omega checkpoint ({VGGT_OMEGA_FILENAME} or model.pt) found in {env_source}"
            )
        # Allow passing a Hugging Face repo ID via AERO3R_VGGT_OMEGA_CKPT (e.g. facebook/VGGT-Omega).
        if not os.path.isabs(env_source) and env_source.count("/") == 1:
            return env_source
        raise FileNotFoundError(f"Configured VGGT-Omega checkpoint not found: {env_source}")

    ckpt_root = checkpoint_root()
    local_candidates = (
        os.path.join(ckpt_root, "VGGT-Omega", VGGT_OMEGA_FILENAME),
        os.path.join(ckpt_root, "VGGT-Omega", "model.pt"),
        os.path.join(ckpt_root, "VGGT-Omega-1B-512", VGGT_OMEGA_FILENAME),
        os.path.join(ckpt_root, "VGGT-Omega-1B-512", "model.pt"),
        os.path.join(ckpt_root, VGGT_OMEGA_FILENAME),
    )
    for candidate in local_candidates:
        if os.path.isfile(candidate):
            return candidate

    return OFFICIAL_HF_REPOS["vggt_omega"]


def resolve_vggt_omega_checkpoint() -> str:
    source = resolve_vggt_omega_source()
    return source if os.path.isfile(source) else _download_vggt_omega_from_hf(source)


def _download_vggt_omega_from_hf(repo_id: str) -> str:
    from huggingface_hub import hf_hub_download

    print(
        f"Downloading VGGT-Omega ({VGGT_OMEGA_FILENAME}) from Hugging Face Hub: {repo_id}"
    )
    try:
        return hf_hub_download(repo_id=repo_id, filename=VGGT_OMEGA_FILENAME)
    except Exception as exc:
        raise FileNotFoundError(
            f"Failed to download {VGGT_OMEGA_FILENAME} from {repo_id} ({exc}). "
            "VGGT-Omega is a gated Hugging Face model: request access at "
            "https://huggingface.co/facebook/VGGT-Omega, log in with `hf auth login`, "
            f"or place {VGGT_OMEGA_FILENAME} under checkpoints/VGGT-Omega/ (or set AERO3R_VGGT_OMEGA_CKPT)."
        ) from exc
