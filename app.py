import io
from pathlib import Path

import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageOps


# ---------------------------- Page configuration ----------------------------
st.set_page_config(
    page_title="MemoryReviveAI | Image Restoration",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------- Styling -------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp {
        background:
          radial-gradient(circle at 85% 4%, rgba(99,102,241,.14), transparent 26%),
          radial-gradient(circle at 8% 22%, rgba(20,184,166,.10), transparent 24%),
          #0b1020;
        color: #eef2ff;
    }
    [data-testid="stHeader"] { background: rgba(11,16,32,.72); }
    [data-testid="stSidebar"] {
        background: #10182b;
        border-right: 1px solid rgba(148,163,184,.14);
    }
    .block-container { padding-top: 2.2rem; max-width: 1280px; }
    h1, h2, h3 { font-family: 'Space Grotesk', sans-serif !important; }
    .hero {
        padding: 2.2rem 2.4rem;
        border: 1px solid rgba(148,163,184,.20);
        border-radius: 26px;
        background: linear-gradient(120deg, rgba(30,41,75,.96), rgba(19,35,55,.88));
        box-shadow: 0 18px 60px rgba(0,0,0,.22);
        margin-bottom: 1.4rem;
    }
    .eyebrow {
        color: #5eead4; font-size: .78rem; font-weight: 700;
        letter-spacing: .18em; text-transform: uppercase;
    }
    .hero h1 { font-size: clamp(2.3rem, 5vw, 4.1rem); line-height: 1.04; margin: .55rem 0; }
    .hero p { color: #bdc8df; font-size: 1.05rem; max-width: 720px; margin-bottom: 0; }
    .gradient-text {
        background: linear-gradient(90deg,#5eead4,#818cf8);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .metric-card {
        background: rgba(20,30,52,.78);
        border: 1px solid rgba(148,163,184,.16);
        border-radius: 18px; padding: 1rem 1.1rem; min-height: 104px;
    }
    .metric-label { color: #94a3b8; font-size: .78rem; text-transform: uppercase; letter-spacing: .08em; }
    .metric-value { color: #f8fafc; font-family: 'Space Grotesk'; font-size: 1.35rem; font-weight: 700; margin-top: .35rem; }
    .section-title { font-family: 'Space Grotesk'; font-size: 1.35rem; font-weight: 700; margin: 1.2rem 0 .7rem; }
    .info-card {
        background: rgba(20,30,52,.68); border: 1px solid rgba(148,163,184,.15);
        border-radius: 18px; padding: 1.15rem 1.25rem; height: 100%;
    }
    .info-card p { color: #aebbd2; margin-bottom: 0; font-size: .92rem; }
    .stButton > button, .stDownloadButton > button {
        border: 0; border-radius: 12px; font-weight: 700; min-height: 2.8rem;
        background: linear-gradient(90deg,#14b8a6,#6366f1); color: white;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        border: 0; color: white; filter: brightness(1.08);
    }
    [data-testid="stFileUploader"] {
        background: rgba(20,30,52,.55); border: 1px dashed rgba(129,140,248,.55);
        border-radius: 16px; padding: .6rem;
    }
    .small-note { color: #94a3b8; font-size: .82rem; }
    [data-testid="stRadio"] > div { gap: .7rem; }
    [data-testid="stSlider"] { padding: .2rem .2rem .8rem; }
    [data-testid="stSelectbox"] label, [data-testid="stFileUploader"] label {
        color: #e2e8f0 !important; font-weight: 600;
    }
    footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------- Model: matches notebook ---------------------------
class TinyResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(x + self.conv2(self.act(self.conv1(x))))


class MemoryReviveAITinyCNN(nn.Module):
    """Four input channels: RGB image plus a normalized noise-level map."""
    def __init__(self, channels: int = 24, blocks: int = 4):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(4, channels, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.body = nn.Sequential(
            *[TinyResidualBlock(channels) for _ in range(blocks)]
        )
        self.body_conv = nn.Conv2d(channels, channels, 3, padding=1)
        self.tail = nn.Conv2d(channels, 3, 3, padding=1)

    def forward(self, x):
        shallow = self.head(x)
        features = self.body(shallow)
        return self.tail(self.body_conv(features) + shallow)


MAX_SIGMA = 75.0


@st.cache_resource(show_spinner="Loading MemoryReviveAI model…")
def load_model(checkpoint_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(4)
    net = MemoryReviveAITinyCNN(channels=24, blocks=4).to(device)
    state = torch.load(checkpoint_path, map_location=device)
    net.load_state_dict(state)
    net.eval()
    return net, device


def make_model_input(noisy: torch.Tensor, sigma: float):
    sigma_map = torch.full(
        (noisy.shape[0], 1, noisy.shape[2], noisy.shape[3]),
        float(sigma) / MAX_SIGMA,
        device=noisy.device,
        dtype=noisy.dtype,
    )
    return torch.cat([noisy, sigma_map], dim=1)


def denoise_tensor(model, noisy: torch.Tensor, sigma: float, device):
    noisy = noisy.to(device)
    with torch.inference_mode():
        predicted_noise = model(make_model_input(noisy, sigma))
        restored = torch.clamp(noisy - predicted_noise, 0.0, 1.0)
    return restored


def denoise_tiled(model, x: torch.Tensor, sigma: float, device,
                  tile: int = 256, overlap: int = 32):
    """Tile large images to keep CPU memory use manageable."""
    _, _, height, width = x.shape
    if height <= tile and width <= tile:
        return denoise_tensor(model, x, sigma, device)

    step = tile - overlap
    output = torch.zeros_like(x, device=device)
    weight = torch.zeros((1, 1, height, width), device=device)

    for top in range(0, height, step):
        for left in range(0, width, step):
            bottom = min(top + tile, height)
            right = min(left + tile, width)
            patch = x[:, :, top:bottom, left:right]
            restored_patch = denoise_tensor(model, patch, sigma, device)
            output[:, :, top:bottom, left:right] += restored_patch
            weight[:, :, top:bottom, left:right] += 1.0

    return output / weight.clamp_min(1.0)


def prepare_image(image: Image.Image):
    image = ImageOps.exif_transpose(image)
    original = image.copy()
    bands = image.getbands()
    has_alpha = "A" in bands
    alpha = image.getchannel("A").copy() if has_alpha else None
    grayscale = image.mode in ("1", "L", "I", "F") or image.mode.startswith("I;")

    rgb = image.convert("RGB")
    array = np.asarray(rgb, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).contiguous()
    return original, tensor, grayscale, has_alpha, alpha


def tensor_to_image(tensor, grayscale: bool, has_alpha: bool, alpha):
    array = (
        tensor[0].detach().cpu().permute(1, 2, 0).numpy() * 255.0
    ).clip(0, 255).astype(np.uint8)
    result = Image.fromarray(array, mode="RGB")
    if grayscale:
        result = result.convert("L")
    if has_alpha:
        if alpha.size != result.size:
            alpha = alpha.resize(result.size, Image.Resampling.BILINEAR)
        result.putalpha(alpha)
    return result


def image_bytes(image: Image.Image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def metric_card(label, value):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div></div>',
        unsafe_allow_html=True,
    )



# -------------------------- Built-in demo images ------------------------------
def make_demo_flower(seed=7, size=512):
    """Create a self-contained flower demo image; no internet connection needed."""
    from PIL import ImageDraw, ImageFilter
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size]
    # Soft garden-like background.
    base = np.zeros((size, size, 3), dtype=np.float32)
    base[..., 0] = 35 + 25 * np.sin(x / 90) + 18 * np.cos(y / 75)
    base[..., 1] = 75 + 45 * np.sin(y / 105) + 18 * np.cos(x / 80)
    base[..., 2] = 45 + 25 * np.cos((x + y) / 100)
    base += rng.normal(0, 3, base.shape)
    img = Image.fromarray(np.uint8(np.clip(base, 0, 255)), "RGB").filter(
        ImageFilter.GaussianBlur(8)
    )
    draw = ImageDraw.Draw(img, "RGBA")
    # Stems and leaves.
    draw.line((250, 500, 270, 245), fill=(45, 125, 73, 255), width=13)
    draw.ellipse((150, 335, 270, 405), fill=(47, 145, 79, 230))
    draw.ellipse((260, 390, 385, 455), fill=(39, 125, 70, 230))
    # Petals.
    cx, cy = 270, 205
    petal_colors = [(244, 112, 151, 255), (255, 155, 174, 255), (231, 91, 139, 255)]
    for i in range(12):
        angle = 2 * np.pi * i / 12
        px = cx + int(78 * np.cos(angle))
        py = cy + int(78 * np.sin(angle))
        r = 56
        draw.ellipse((px-r, py-r, px+r, py+r), fill=petal_colors[i % len(petal_colors)])
    draw.ellipse((cx-57, cy-57, cx+57, cy+57), fill=(255, 203, 72, 255))
    draw.ellipse((cx-27, cy-27, cx+27, cy+27), fill=(130, 76, 33, 255))
    # A second, smaller flower in the background.
    cx2, cy2 = 405, 365
    for i in range(8):
        angle = 2 * np.pi * i / 8
        px = cx2 + int(35 * np.cos(angle))
        py = cy2 + int(35 * np.sin(angle))
        draw.ellipse((px-27, py-27, px+27, py+27), fill=(245, 188, 225, 220))
    draw.ellipse((cx2-22, cy2-22, cx2+22, cy2+22), fill=(255, 207, 84, 255))
    return img


def make_demo_landscape(seed=21, size=512):
    from PIL import ImageDraw
    y, x = np.mgrid[0:size, 0:size]
    sky = np.zeros((size, size, 3), dtype=np.float32)
    t = y / size
    sky[..., 0] = 40 + 100 * (1 - t)
    sky[..., 1] = 95 + 85 * (1 - t)
    sky[..., 2] = 145 + 75 * (1 - t)
    img = Image.fromarray(np.uint8(np.clip(sky, 0, 255)), "RGB")
    draw = ImageDraw.Draw(img, "RGBA")
    draw.ellipse((335, 65, 445, 175), fill=(255, 218, 130, 255))
    draw.polygon([(0, 340), (120, 190), (250, 345)], fill=(66, 105, 111, 255))
    draw.polygon([(140, 350), (340, 170), (512, 355)], fill=(54, 91, 103, 255))
    draw.polygon([(0, 390), (190, 300), (350, 400), (512, 315), (512, 512), (0, 512)],
                 fill=(48, 120, 88, 255))
    draw.polygon([(0, 450), (170, 380), (330, 455), (512, 390), (512, 512), (0, 512)],
                 fill=(34, 91, 70, 255))
    return img


def make_demo_stilllife(seed=31, size=512):
    from PIL import ImageDraw
    y, x = np.mgrid[0:size, 0:size]
    arr = np.zeros((size, size, 3), dtype=np.float32)
    arr[..., 0] = 222 - 30 * y / size
    arr[..., 1] = 190 - 20 * y / size
    arr[..., 2] = 150 - 10 * y / size
    img = Image.fromarray(np.uint8(np.clip(arr, 0, 255)), "RGB")
    draw = ImageDraw.Draw(img, "RGBA")
    draw.ellipse((80, 245, 275, 440), fill=(197, 54, 49, 255))
    draw.ellipse((240, 215, 420, 405), fill=(244, 172, 42, 255))
    draw.ellipse((160, 180, 230, 250), fill=(220, 245, 220, 255))
    draw.line((185, 245, 205, 185), fill=(49, 112, 57, 255), width=10)
    draw.line((330, 225, 355, 170), fill=(49, 112, 57, 255), width=10)
    return img


def add_demo_noise(clean_image, sigma):
    arr = np.asarray(clean_image.convert("RGB"), dtype=np.float32) / 255.0
    rng = np.random.default_rng(1234)
    noisy = np.clip(arr + rng.normal(0, float(sigma) / 255.0, arr.shape), 0, 1)
    return Image.fromarray(np.uint8(noisy * 255), "RGB")


# -------------------------------- Sidebar -------------------------------------
with st.sidebar:
    st.markdown("## ✨ MemoryReviveAI")
    st.caption("AI-powered image restoration")
    st.divider()

    st.markdown("### Restoration settings")
    sigma = st.slider(
        "Noise strength (σ)",
        min_value=5, max_value=75, value=25, step=1,
        help="Select the estimated noise level used to condition the model.",
    )
    st.caption("Higher σ = stronger assumed noise.")

    st.divider()
    st.markdown("### Image source")
    image_source = st.radio(
        "Choose input",
        ["Try demo image", "Upload my image"],
        index=0,
    )

    demo_names = [
        "Flower close-up (recommended)",
        "Mountain landscape",
        "Fruit still life",
    ]
    if image_source == "Try demo image":
        demo_choice = st.selectbox("Demo samples", demo_names)
    else:
        demo_choice = demo_names[0]

    st.divider()
    st.markdown("### Model information")
    st.caption("Architecture: Tiny Residual CNN")
    st.caption("Input: RGB + noise-level map")
    
    st.caption("Checkpoint: pixelrevive_tinycnn_stream_dynamic_v4.pth")

# --------------------------------- Main UI ------------------------------------
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">AI-powered image restoration</div>
      <h1>Bring your images<br><span class="gradient-text">back to life.</span></h1>
      <p>Explore the demo images or upload your own photo. Adjust the noise strength
      and preview how MemoryReviveAI restores image details.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

m1, m2 = st.columns(2, gap="large")
with m1:
    metric_card("Model", "Tiny Residual CNN")
with m2:
    metric_card("Noise training", "5 noise families")


st.markdown('<div class="section-title">Restoration workspace</div>', unsafe_allow_html=True)

st.markdown(
    '<div class="info-card"><b>Image restoration workspace</b>'
    '<p>Choose a demo sample or upload your own image. Adjust noise strength from the sidebar.</p></div>',
    unsafe_allow_html=True,
)

uploaded_file = None
if image_source == "Try demo image":
    demo_builders = {
        demo_names[0]: make_demo_flower,
        demo_names[1]: make_demo_landscape,
        demo_names[2]: make_demo_stilllife,
    }
    clean_demo = demo_builders[demo_choice]()
    noisy_demo = add_demo_noise(clean_demo, sigma)
    original = noisy_demo
    input_tensor = torch.from_numpy(
        np.asarray(noisy_demo, dtype=np.float32) / 255.0
    ).permute(2, 0, 1).unsqueeze(0).contiguous()
    was_grayscale, has_alpha, alpha = False, False, None
    display_name = f"Demo · {demo_choice}"
else:
    uploaded_file = st.file_uploader(
        "Upload an image to denoise",
        type=["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff"],
        help="Supported formats: PNG, JPG, JPEG, WEBP, BMP and TIFF.",
    )
    if uploaded_file is not None:
        source_image = Image.open(uploaded_file)
        original, input_tensor, was_grayscale, has_alpha, alpha = prepare_image(source_image)
        display_name = uploaded_file.name

if image_source == "Try demo image" or uploaded_file is not None:
    width, height = original.size
    st.caption(f"{display_name}  •  {width:,} × {height:,} px  •  σ = {sigma}")
    preview_col, details_col = st.columns([1.35, 0.65], gap="large")
    with preview_col:
        st.image(original, caption="Input image · noisy preview", use_container_width=True)
    with details_col:
        st.markdown(
            '<div class="info-card"><div class="eyebrow">Ready to restore</div>'
            '<h3>Image preview</h3><p>Your selected image is ready for denoising. '
            'Use the Restore button to compare the input and restored result.</p></div>',
            unsafe_allow_html=True,
        )
        st.write("")
        st.write(f"**Dimensions:** {width} × {height} px")
        st.write(f"**Noise strength:** σ = {sigma}")
    if st.button("✨ Restore image", type="primary", use_container_width=True):
        checkpoint = Path(__file__).resolve().parent / "pixelrevive_tinycnn_stream_dynamic_v4.pth"
        if not checkpoint.exists():
            st.error(
                "Model checkpoint not found. Place "
                "'pixelrevive_tinycnn_stream_dynamic_v4.pth' in the same folder as app.py."
            )
        else:
            try:
                model, device = load_model(str(checkpoint))
                with st.spinner("MemoryReviveAI is restoring your image…"):
                    restored_tensor = denoise_tiled(model, input_tensor, float(sigma), device)
                    restored_image = tensor_to_image(
                        restored_tensor, was_grayscale, has_alpha, alpha
                    )
                st.success(f"Restoration complete · running on {device.type.upper()}")
                st.markdown('<div class="section-title">Restoration comparison</div>', unsafe_allow_html=True)
                col_a, col_b = st.columns(2, gap="medium")
                with col_a:
                    st.image(original, caption="BEFORE  ·  Noisy input", use_container_width=True)
                with col_b:
                    st.image(restored_image, caption="AFTER  ·  Restored output", use_container_width=True)
                st.download_button(
                    "⬇️ Download restored image",
                    data=image_bytes(restored_image),
                    file_name=f"memoryreviveai_{Path(display_name).stem}.png",
                    mime="image/png",
                    use_container_width=True,
                )
                st.caption(
                    f"Noise conditioning used: σ = {sigma}. This is the selected estimate, "
                    "not an automatic measurement of image noise."
                )
            except Exception as exc:
                st.error(f"Could not restore this image: {exc}")
else:
    st.markdown(
        '<div class="info-card"><h3>Your workspace is ready</h3>'
        '<p>Upload a photo above, or choose a demo image to test MemoryReviveAI.</p></div>',
        unsafe_allow_html=True,
    )

st.divider()
st.markdown(
    """
    <div style="text-align:center; color:#8290aa; padding:.5rem 0 1rem;">
      <b>MemoryReviveAI</b> · Built with Streamlit and PyTorch<br>
      <span style="font-size:.8rem;">A research prototype for image denoising. Results can vary on
      real-world noise because the model was trained using synthetic noise on Flowers102 images.</span>
    </div>
    """,
    unsafe_allow_html=True,
)
