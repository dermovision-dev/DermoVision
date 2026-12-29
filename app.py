import os
import glob
from datetime import datetime
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image, ImageDraw
import timm
import gradio as gr
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image as RLImage, Table, TableStyle, HRFlowable
)

# ---------------- CONFIG ----------------
APP_TITLE = "Automated Dermatoscopic Lesion Diagnosis via Deep Transfer Learning"
APP_SUBTITLE = "Explainable Skin Lesion Classification System — EfficientNet-B0 + Focal Loss + Grad-CAM"

MODEL_PATH = os.path.join("models", "best_efficientnet_b0.pth")
DATA_DIR = "data"
OUTPUT_DIR = "outputs"
MODEL_NAME = "efficientnet_b0"
IMG_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = ["nv", "mel", "bkl", "bcc", "akiec", "vasc", "df"]

CLASS_INFO = {
    "nv": {
        "name": "Melanocytic Nevi (Benign Mole)",
        "risk": "Low Risk — Benign",
        "color": "#34d399",
        "pdf_color": "#059669",
        "bg": "rgba(52, 211, 153, 0.14)",
        "simple_summary": (
            "This looks like a normal, harmless mole. Most adults have several of these, "
            "and they are usually not dangerous."
        ),
        "next_steps": (
            "No urgent action is typically needed. Simply keep an eye on it every few months "
            "for any sudden change in size, shape, or color."
        ),
        "treatment": (
            "Usually no medicine or treatment is needed. Protect the skin with daily "
            "broad-spectrum sunscreen (SPF 30+). If a mole becomes irritated by clothing or "
            "cosmetically bothersome, a dermatologist can remove it safely."
        ),
    },
    "mel": {
        "name": "Melanoma",
        "risk": "High Risk — Malignant",
        "color": "#fb7185",
        "pdf_color": "#e11d48",
        "bg": "rgba(251, 113, 133, 0.14)",
        "simple_summary": (
            "This pattern shows features linked to melanoma, a serious type of skin cancer. "
            "Catching it early makes treatment much more effective."
        ),
        "next_steps": (
            "Book an appointment with a dermatologist as soon as possible for a proper "
            "in-person exam (and possibly a biopsy). Do not try to treat this at home."
        ),
        "treatment": (
            "Over-the-counter creams cannot treat melanoma. Standard medical care by a specialist "
            "typically involves surgical removal. For advanced cases, doctors may prescribe "
            "immunotherapy (e.g., pembrolizumab, nivolumab) or targeted therapy (e.g., BRAF/MEK inhibitors)."
        ),
    },
    "bkl": {
        "name": "Benign Keratosis-like Lesions",
        "risk": "Low Risk — Benign",
        "color": "#34d399",
        "pdf_color": "#059669",
        "bg": "rgba(52, 211, 153, 0.14)",
        "simple_summary": (
            "This appears to be a harmless, non-cancerous skin spot (such as an age spot "
            "or a slightly raised seborrheic keratosis). It is very common as skin ages or gets sun exposure."
        ),
        "next_steps": (
            "Generally nothing to worry about. See a doctor only if it starts bleeding, "
            "itching badly, growing fast, or changing color."
        ),
        "treatment": (
            "Usually no medicine is required. For mild dryness or irritation, gentle "
            "moisturizers or anti-itch creams (e.g., mild hydrocortisone) may soothe the skin "
            "if advised by a doctor. For cosmetic removal, dermatologists commonly use "
            "cryotherapy (freezing) or gentle topical retinoids/lighteners (for flat sun spots)."
        ),
    },
    "bcc": {
        "name": "Basal Cell Carcinoma",
        "risk": "High Risk — Malignant",
        "color": "#fb7185",
        "pdf_color": "#e11d48",
        "bg": "rgba(251, 113, 133, 0.14)",
        "simple_summary": (
            "This pattern resembles basal cell carcinoma, the most common type of skin cancer. "
            "It usually grows very slowly and rarely spreads, but it should still be treated."
        ),
        "next_steps": (
            "Schedule a visit with a dermatologist to have this confirmed and removed safely. "
            "Avoid scratching or applying home remedies."
        ),
        "treatment": (
            "Doctors typically remove it with a minor surgical procedure or Mohs surgery. "
            "For very shallow/superficial cases, a dermatologist may prescribe topical medicines such as "
            "imiquimod (Aldara) or 5-fluorouracil (5-FU) cream."
        ),
    },
    "akiec": {
        "name": "Actinic Keratoses / Bowen's Disease",
        "risk": "Moderate Risk — Pre-Cancerous",
        "color": "#fbbf24",
        "pdf_color": "#d97706",
        "bg": "rgba(251, 191, 36, 0.14)",
        "simple_summary": (
            "This looks like a sun-damaged, pre-cancerous patch (a warning sign on the skin). "
            "It is not yet aggressive cancer, but if ignored it can sometimes turn into skin cancer over time."
        ),
        "next_steps": (
            "Visit a dermatologist for a routine checkup and treatment plan. "
            "Protect the area from direct sunlight right away."
        ),
        "treatment": (
            "Dermatologists commonly treat these with cryotherapy (freezing) or prescription "
            "topical creams such as 5-fluorouracil (5-FU), imiquimod, diclofenac 3% gel, "
            "or tirbanibulin. Daily SPF 30–50 sunscreen is essential to prevent new spots."
        ),
    },
    "vasc": {
        "name": "Vascular Lesions",
        "risk": "Low Risk — Benign",
        "color": "#34d399",
        "pdf_color": "#059669",
        "bg": "rgba(52, 211, 153, 0.14)",
        "simple_summary": (
            "This looks like a harmless blood vessel spot (like a tiny red cherry angioma). "
            "These are very common and not cancerous."
        ),
        "next_steps": (
            "No treatment is usually needed unless it gets bumped frequently and bleeds."
        ),
        "treatment": (
            "Usually no medicine is required. If you want it removed for comfort or appearance, "
            "a dermatologist can quickly treat it with laser therapy or electrocautery."
        ),
    },
    "df": {
        "name": "Dermatofibroma",
        "risk": "Low Risk — Benign",
        "color": "#34d399",
        "pdf_color": "#059669",
        "bg": "rgba(52, 211, 153, 0.14)",
        "simple_summary": (
            "This resembles a harmless, firm skin bump (often appearing after a minor bug bite "
            "or small injury). It is non-cancerous and usually stays the same size."
        ),
        "next_steps": (
            "Generally safe to leave alone. Check with a doctor only if it becomes painful or grows rapidly."
        ),
        "treatment": (
            "Typically no medicine is needed. Avoid squeezing or picking at it. If it is painful "
            "or irritated, a dermatologist may occasionally suggest a minor excision or a "
            "small steroid injection to flatten it."
        ),
    },
}

# ---------------- LOAD MODEL ----------------
model = timm.create_model(MODEL_NAME, pretrained=False, num_classes=len(CLASS_NAMES))
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE).eval()

target_layers = [model.conv_head]
cam = GradCAM(model=model, target_layers=target_layers)

tfms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# Auto-load 14 sample dermatoscopic images
sample_images = glob.glob(os.path.join(DATA_DIR, "**", "*.jpg"), recursive=True)[:14]

def load_plot(filename):
    path = os.path.join(OUTPUT_DIR, filename)
    return path if os.path.exists(path) else None

# ---------------- PDF GENERATOR ----------------
def generate_pdf_report(orig_pil, heatmap_np, top_cls, probs, timestamp):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    orig_path = os.path.join(OUTPUT_DIR, "_report_orig.png")
    cam_path = os.path.join(OUTPUT_DIR, "_report_cam.png")
    pdf_path = os.path.join(OUTPUT_DIR, "Diagnosis_Report.pdf")

    orig_pil.save(orig_path)
    Image.fromarray(heatmap_np).save(cam_path)

    info = CLASS_INFO[top_cls]
    top_idx = CLASS_NAMES.index(top_cls)
    top_conf = float(probs[top_idx]) * 100

    doc = SimpleDocTemplate(
        pdf_path, pagesize=A4,
        leftMargin=0.6 * inch, rightMargin=0.6 * inch,
        topMargin=0.55 * inch, bottomMargin=0.55 * inch,
    )
    styles = getSampleStyleSheet()
    header_title = ParagraphStyle(
        "HeaderTitle", parent=styles["Heading1"],
        fontSize=15, leading=19, textColor=colors.white, spaceAfter=2
    )
    header_sub = ParagraphStyle(
        "HeaderSub", parent=styles["Normal"],
        fontSize=8.5, textColor=colors.HexColor("#a5f3fc")
    )
    section_style = ParagraphStyle(
        "Section", parent=styles["Heading2"],
        fontSize=11, textColor=colors.HexColor("#0e7490"), spaceBefore=12, spaceAfter=4
    )
    body_style = ParagraphStyle(
        "Body", parent=styles["Normal"],
        fontSize=9.8, leading=14, textColor=colors.HexColor("#1e293b")
    )
    disclaimer_style = ParagraphStyle(
        "Disclaimer", parent=styles["Normal"],
        fontSize=8.2, leading=11.5, textColor=colors.HexColor("#64748b")
    )

    banner = Table(
        [[Paragraph(APP_TITLE, header_title)],
         [Paragraph(
             f"Report Generated: {timestamp} &nbsp;|&nbsp; EfficientNet-B0 &nbsp;|&nbsp; HAM10000 &nbsp;|&nbsp; Grad-CAM",
             header_sub
         )]],
        colWidths=[7.0 * inch],
    )
    banner.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#0b1526")),
        ("LINEBELOW", (0, 1), (-1, 1), 3.5, colors.HexColor("#06b6d4")),
        ("LEFTPADDING", (0, 0), (-1, -1), 16),
        ("RIGHTPADDING", (0, 0), (-1, -1), 16),
        ("TOPPADDING", (0, 0), (0, 0), 14),
        ("BOTTOMPADDING", (0, 1), (0, 1), 12),
    ]))

    story = [banner, Spacer(1, 14)]

    summary_data = [
        ["Primary Prediction", f"{info['name']} ({top_cls.upper()})"],
        ["Model Confidence", f"{top_conf:.2f}%"],
        ["Risk Category", info["risk"]],
    ]
    summary_table = Table(summary_data, colWidths=[1.9 * inch, 5.1 * inch])
    summary_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#ecfeff")),
        ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#0f172a")),
        ("TEXTCOLOR", (1, 2), (1, 2), colors.HexColor(info["pdf_color"])),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (1, 2), (1, 2), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("GRID", (0, 0), (-1, -1), 0.6, colors.HexColor("#cbd5e1")),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    story.append(summary_table)
    story.append(Spacer(1, 12))

    story.append(Paragraph("VISUAL ANALYSIS & GRAD-CAM EXPLAINABILITY", section_style))
    img_table = Table(
        [
            [RLImage(orig_path, width=2.45 * inch, height=2.45 * inch),
             RLImage(cam_path, width=2.45 * inch, height=2.45 * inch)],
            ["Original Dermatoscopic Image", "Grad-CAM Attention Map (Model Focus)"],
        ],
        colWidths=[3.5 * inch, 3.5 * inch],
    )
    img_table.setStyle(TableStyle([
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("FONTSIZE", (0, 1), (-1, 1), 8.8),
        ("TEXTCOLOR", (0, 1), (-1, 1), colors.HexColor("#475569")),
        ("TOPPADDING", (0, 1), (-1, 1), 5),
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f8fafc")),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("TOPPADDING", (0, 0), (-1, 0), 10),
        ("BOTTOMPADDING", (0, 1), (-1, 1), 8),
    ]))
    story.append(img_table)

    story.append(Paragraph("TOP 3 DIFFERENTIAL PROBABILITIES", section_style))
    sorted_idx = np.argsort(probs)[::-1][:3]
    prob_rows = [["Condition", "Code", "Probability"]]
    for i in sorted_idx:
        c = CLASS_NAMES[i]
        prob_rows.append([CLASS_INFO[c]["name"], c.upper(), f"{float(probs[i]) * 100:.2f}%"])
    prob_table = Table(prob_rows, colWidths=[4.3 * inch, 1.1 * inch, 1.6 * inch])
    prob_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0e7490")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#ecfeff")]),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(prob_table)

    story.append(Paragraph("IN SIMPLE LANGUAGE", section_style))
    story.append(Paragraph(info["simple_summary"], body_style))

    story.append(Paragraph("RECOMMENDED NEXT STEPS", section_style))
    story.append(Paragraph(info["next_steps"], body_style))

    story.append(Paragraph("COMMON CLINICAL TREATMENTS / MEDICATIONS (Educational Info Only)", section_style))
    story.append(Paragraph(info["treatment"], body_style))

    story.append(Spacer(1, 14))
    story.append(HRFlowable(width="100%", thickness=0.6, color=colors.HexColor("#cbd5e1"), spaceAfter=7))
    story.append(Paragraph(
        "<b>Educational Disclaimer:</b> This report was generated by an academic deep learning project "
        "trained on the HAM10000 dataset. It is not a certified medical device, diagnosis, or prescription. "
        "Always consult a qualified dermatologist before starting any treatment.",
        disclaimer_style,
    ))

    doc.build(story)
    return pdf_path

# ---------------- PREDICTION ----------------
def predict(image):
    if image is None:
        empty_card = (
            "<div class='result-placeholder'>Upload a dermatoscopic image and click "
            "<b>Analyze Lesion</b> to generate the plain-language summary, risk level, "
            "and Grad-CAM attention map.</div>"
        )
        return None, None, empty_card, "", None

    h, w = image.shape[:2]
    aspect = max(w, h) / max(1, min(w, h))

    orig = Image.fromarray(image).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    rgb_img = np.float32(orig) / 255.0
    input_tensor = tfms(orig).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(input_tensor)
        probs = F.softmax(logits, dim=1)[0].cpu().numpy()

    top_idx = int(np.argmax(probs))
    top_cls = CLASS_NAMES[top_idx]
    info = CLASS_INFO[top_cls]
    top_conf = float(probs[top_idx]) * 100

    scores = {CLASS_INFO[cls]["name"]: float(probs[i]) for i, cls in enumerate(CLASS_NAMES)}

    grayscale_cam = cam(input_tensor=input_tensor, targets=None)[0, :]
    heatmap = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)

    warnings = []
    if aspect > 1.45:
        warnings.append(
            "<b>Mobile Photo Detected:</b> This image looks like a standard phone photo rather than a "
            "zoomed-in dermatoscopic scan. Crop tightly around the lesion in bright, even light for better results."
        )
    if top_conf < 55:
        warnings.append(
            "<b>Low Confidence Notice:</b> Confidence is below 55%. Please consult a dermatologist "
            "for an accurate in-person examination."
        )

    conf_warning = ""
    if warnings:
        joined = "<br>".join(warnings)
        conf_warning = (
            "<div style='margin-top:12px; padding:10px 14px; border-radius:8px; "
            "background:rgba(251,191,36,0.12); border:1px solid rgba(251,191,36,0.45); "
            f"color:#fde68a; font-size:13px; line-height:1.5;'>{joined}</div>"
        )

    card_html = f"""
    <div style="background:#0b1526; border:1px solid #1c3252; border-left:5px solid {info['color']};
                border-radius:14px; padding:20px 24px; box-shadow:0 8px 28px rgba(0,0,0,0.4);">
        <div style="display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:10px;">
            <div>
                <div style="font-size:11px; text-transform:uppercase; letter-spacing:1.3px; color:#22d3ee;">
                    Primary AI Prediction
                </div>
                <div style="font-size:24px; font-weight:800; color:#f8fafc; margin:4px 0 8px 0;">
                    {info['name']}
                </div>
                <span style="display:inline-block; background:{info['bg']}; color:{info['color']};
                             border:1px solid {info['color']}; padding:4px 12px; border-radius:20px;
                             font-size:12px; font-weight:700;">
                    {info['risk']}
                </span>
            </div>
            <div style="text-align:right; background:#060e1c; border:1px solid #1c3252; padding:10px 16px; border-radius:10px;">
                <div style="font-size:28px; font-weight:800; color:{info['color']}; line-height:1;">{top_conf:.1f}%</div>
                <div style="font-size:11px; color:#94a3b8; margin-top:4px;">Model Confidence</div>
            </div>
        </div>

        <hr style="border:none; border-top:1px solid #1c3252; margin:14px 0;">

        <div style="margin-bottom:10px;">
            <div style="font-size:11.5px; font-weight:700; color:#22d3ee; text-transform:uppercase; letter-spacing:0.7px;">
                In Simple Language
            </div>
            <div style="color:#e2e8f0; font-size:14px; line-height:1.55; margin-top:3px;">
                {info['simple_summary']}
            </div>
        </div>

        <div style="margin-bottom:10px;">
            <div style="font-size:11.5px; font-weight:700; color:#22d3ee; text-transform:uppercase; letter-spacing:0.7px;">
                What To Do Next
            </div>
            <div style="color:#cbd5e1; font-size:14px; line-height:1.55; margin-top:3px;">
                {info['next_steps']}
            </div>
        </div>

        <div style="background:rgba(6,182,212,0.10); border:1px solid rgba(34,211,238,0.28);
                    border-radius:10px; padding:12px 14px; margin-top:12px;">
            <div style="font-size:11.5px; font-weight:700; color:#67e8f9; text-transform:uppercase; letter-spacing:0.7px;">
                Common Clinical Treatments / Medications (Educational Info Only)
            </div>
            <div style="color:#e2e8f0; font-size:13.5px; line-height:1.55; margin-top:4px;">
                {info['treatment']}
            </div>
            <div style="color:#94a3b8; font-size:11.5px; margin-top:6px;">
                Always confirm any medication or cream with a licensed dermatologist or doctor before use.
            </div>
        </div>
        {conf_warning}
    </div>
    """

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")

    report_text = (
        f"{APP_TITLE}\n"
        f"Report Generated: {timestamp}\n"
        f"Model: EfficientNet-B0 (HAM10000 Dataset, Focal Loss, Grad-CAM)\n\n"
        f"Primary Prediction: {info['name']} ({top_cls.upper()})\n"
        f"Confidence Score: {top_conf:.2f}%\n"
        f"Risk Category: {info['risk']}\n\n"
        f"In Simple Language:\n{info['simple_summary']}\n\n"
        f"Recommended Next Steps:\n{info['next_steps']}\n\n"
        f"Common Clinical Treatments / Medications (Educational Info Only):\n{info['treatment']}"
    )

    pdf_path = generate_pdf_report(orig, heatmap, top_cls, probs, timestamp)
    return scores, heatmap, card_html, report_text, pdf_path

def clear_all():
    empty_card = (
        "<div class='result-placeholder'>Upload a dermatoscopic image and click "
        "<b>Analyze Lesion</b> to generate the plain-language summary, risk level, "
        "and Grad-CAM attention map.</div>"
    )
    return None, None, None, empty_card, "", None

# ---------------- EMBEDDED FAVICON ----------------
FAVICON_HEAD = """
<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E%3Crect width='64' height='64' rx='14' fill='%230891b2'/%3E%3Crect x='25' y='14' width='14' height='36' fill='%23ffffff'/%3E%3Crect x='14' y='25' width='36' height='14' fill='%23ffffff'/%3E%3C/svg%3E">
"""

# ---------------- CUSTOM CSS ----------------
CUSTOM_CSS = """
body, .gradio-container {
    background: radial-gradient(circle at top right, #0c2238 0%, #040b16 55%, #020610 100%) !important;
    max-width: 1280px !important;
    margin: auto !important;
    font-family: 'Inter', 'Segoe UI', system-ui, sans-serif !important;
}
.hero-banner {
    background: linear-gradient(125deg, #071222 0%, #0c233a 52%, #0891b2 100%);
    padding: 32px 38px;
    border-radius: 18px;
    margin-bottom: 18px;
    border: 1px solid #1e3a5f;
    box-shadow: 0 16px 40px rgba(0, 0, 0, 0.5);
}
.hero-title {
    font-size: 28px;
    font-weight: 800;
    color: #f8fafc;
    margin: 0 0 8px 0;
    letter-spacing: -0.4px;
    line-height: 1.25;
}
.hero-subtitle {
    font-size: 14.5px;
    color: #cffafe;
    margin: 0 0 16px 0;
}
.pill-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
}
.pill {
    background: rgba(34, 211, 238, 0.14);
    border: 1px solid rgba(34, 211, 238, 0.4);
    color: #a5f3fc;
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
}
.card-title {
    font-size: 12.5px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.9px;
    color: #22d3ee;
    margin: 4px 0 8px 0;
}
.result-placeholder {
    background: #0b1526;
    border: 1px dashed #244066;
    border-radius: 12px;
    padding: 24px;
    color: #94a3b8;
    font-size: 14px;
}
.analyze-btn {
    background: linear-gradient(90deg, #06b6d4, #0f766e) !important;
    border: none !important;
    color: #ffffff !important;
    font-weight: 700 !important;
    font-size: 15px !important;
    padding: 12px !important;
    border-radius: 10px !important;
    box-shadow: 0 4px 18px rgba(6, 182, 212, 0.35) !important;
}
.analyze-btn:hover { opacity: 0.92 !important; }
.abcde-box {
    background: #0b1526;
    border: 1px solid #1c3252;
    border-radius: 12px;
    padding: 14px 16px;
    margin-top: 12px;
    font-size: 13px;
    color: #cbd5e1;
    line-height: 1.65;
}
.disclaimer-box {
    background: rgba(251, 191, 36, 0.08);
    border: 1px solid rgba(251, 191, 36, 0.35);
    border-radius: 10px;
    padding: 12px 16px;
    font-size: 13px;
    color: #fde68a;
    margin-top: 16px;
}
footer, .built-with, .show-api {
    display: none !important;
}
"""

# ---------------- UI ----------------
with gr.Blocks(
    theme=gr.themes.Base(primary_hue="cyan", neutral_hue="slate"),
    css=CUSTOM_CSS,
    title=APP_TITLE,
    head=FAVICON_HEAD,
) as demo:
    gr.HTML(f"""
    <div class="hero-banner">
        <div class="hero-title">{APP_TITLE}</div>
        <p class="hero-subtitle">{APP_SUBTITLE}</p>
        <div class="pill-row">
            <span class="pill">Model: EfficientNet-B0</span>
            <span class="pill">Dataset: HAM10000 (7 Classes)</span>
            <span class="pill">Loss: Focal Loss</span>
            <span class="pill">Explainability: Grad-CAM</span>
            <span class="pill">Validation: GroupShuffleSplit</span>
        </div>
    </div>
    """)

    with gr.Tabs():
        with gr.Tab("Live Diagnosis"):
            with gr.Row():
                with gr.Column(scale=5):
                    gr.HTML('<div class="card-title">1. Upload Dermatoscopic Image</div>')
                    img_input = gr.Image(
                        label="Skin Lesion Photo (Best: zoomed-in dermatoscopic close-up)",
                        type="numpy",
                        height=330,
                    )
                    with gr.Row():
                        clear_btn = gr.Button("Clear", variant="secondary")
                        analyze_btn = gr.Button("Analyze Lesion", elem_classes="analyze-btn")

                    gr.HTML("""
                    <div class="abcde-box">
                        <div style="color:#22d3ee; font-weight:700; font-size:12px; text-transform:uppercase; letter-spacing:0.6px; margin-bottom:6px;">
                            Mobile Camera Tip
                        </div>
                        If using a phone camera, take a <b>sharp, well-lit close-up</b> and crop tightly around the spot.
                        Avoid shadows, flash glare, and wide background skin.
                    </div>
                    <div class="abcde-box">
                        <div style="color:#22d3ee; font-weight:700; font-size:12px; text-transform:uppercase; letter-spacing:0.6px; margin-bottom:6px;">
                            ABCDE Warning Signs — When to See a Doctor
                        </div>
                        <b>A — Asymmetry:</b> One half doesn't match the other.<br>
                        <b>B — Border:</b> Irregular, jagged, or blurred edges.<br>
                        <b>C — Color:</b> Multiple colors (brown, black, red, white).<br>
                        <b>D — Diameter:</b> Larger than 6 mm (pencil eraser size).<br>
                        <b>E — Evolving:</b> Changing in size, shape, or symptoms over time.
                    </div>
                    """)

                with gr.Column(scale=7):
                    gr.HTML('<div class="card-title">2. Diagnostic Summary & Explainability</div>')
                    risk_output = gr.HTML(
                        "<div class='result-placeholder'>Upload a dermatoscopic image and click "
                        "<b>Analyze Lesion</b> to generate the plain-language summary, risk level, "
                        "and Grad-CAM attention map.</div>"
                    )
                    with gr.Row():
                        label_output = gr.Label(num_top_classes=3, label="Top 3 Predicted Conditions")
                        cam_output = gr.Image(label="Grad-CAM Attention Map", height=250)

                    report_output = gr.Textbox(
                        label="Full Summary Report (Select All & Copy)",
                        lines=7,
                        interactive=False,
                    )
                    download_btn = gr.File(label="Download PDF Report (Diagnosis_Report.pdf)")

            if sample_images:
                gr.HTML('<div class="card-title" style="margin-top:16px;">Quick Test — Sample Dermatoscopic Images (14 Samples)</div>')
                gr.Examples(
                    examples=sample_images,
                    inputs=img_input,
                    examples_per_page=14,
                    label="Click any sample below to load it into the uploader",
                )

        with gr.Tab("Model Performance"):
            gr.Markdown("### Training Curves, Confusion Matrix & Sample Grad-CAM")
            with gr.Row():
                gr.Image(value=load_plot("training_curves.png"), label="Training & Validation Curves")
                gr.Image(value=load_plot("confusion_matrix.png"), label="Confusion Matrix (HAM10000 Val Split)")
            gr.Image(value=load_plot("gradcam_sample.png"), label="Sample Grad-CAM Visualization")

        with gr.Tab("About & Disease Guide"):
            gr.Markdown(f"""
### About {APP_TITLE}
**{APP_TITLE}** is an end-to-end medical image classification system built with **PyTorch**, **timm (EfficientNet-B0)**, **Focal Loss**, and **Grad-CAM** to assist with visual inspection of dermatoscopic skin lesions across the 7 **HAM10000** diagnostic categories.

#### Supported Lesion Categories & General Care Overview
| Code | Condition | Risk Level | Simple Explanation |
| :--- | :--- | :--- | :--- |
| **nv** | Melanocytic Nevi | Low Risk (Benign) | Normal harmless mole; monitor with ABCDE rule |
| **bkl** | Benign Keratosis-like Lesions | Low Risk (Benign) | Common non-cancerous age/sun spot |
| **vasc** | Vascular Lesions | Low Risk (Benign) | Harmless blood vessel spot (e.g., cherry angioma) |
| **df** | Dermatofibroma | Low Risk (Benign) | Harmless firm skin bump, often after minor injury |
| **akiec** | Actinic Keratoses / Bowen's | Moderate Risk (Pre-cancerous) | Sun-damaged patch that should be checked by a doctor |
| **bcc** | Basal Cell Carcinoma | High Risk (Malignant) | Common slow-growing skin cancer requiring removal |
| **mel** | Melanoma | High Risk (Malignant) | Serious skin cancer; prompt dermatologist visit advised |
            """)

    gr.HTML(f"""
    <div class="disclaimer-box">
        <b>Educational Disclaimer:</b> {APP_TITLE} is an academic deep learning project trained on the HAM10000 dataset.
        It is <b>not</b> a certified medical device, does not provide a medical diagnosis, and does not prescribe medication.
        Always consult a qualified dermatologist for any skin concerns or before starting any treatment.
    </div>
    <div style="text-align:center; color:#475569; font-size:12px; padding:18px 0 8px 0; border-top:1px solid #1c3252; margin-top:18px;">
        {APP_TITLE} &nbsp;•&nbsp; EfficientNet-B0 &nbsp;•&nbsp; HAM10000 &nbsp;•&nbsp; Grad-CAM Explainability
    </div>
    """)

    analyze_btn.click(
        fn=predict,
        inputs=img_input,
        outputs=[label_output, cam_output, risk_output, report_output, download_btn],
    )
    clear_btn.click(
        fn=clear_all,
        outputs=[img_input, label_output, cam_output, risk_output, report_output, download_btn],
    )

# ---------------- PNG FAVICON GENERATOR ----------------
def create_png_favicon():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, "favicon.png")
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([2, 2, 62, 62], radius=14, fill=(8, 145, 178, 255))
    draw.rounded_rectangle([6, 6, 58, 58], radius=11, outline=(103, 232, 249, 180), width=2)
    draw.rectangle([25, 14, 39, 50], fill=(255, 255, 255, 255))
    draw.rectangle([14, 25, 50, 39], fill=(255, 255, 255, 255))
    img.save(path, "PNG")
    return path

if __name__ == "__main__":
    favicon_file = create_png_favicon()
    demo.launch(favicon_path=favicon_file, share=True)