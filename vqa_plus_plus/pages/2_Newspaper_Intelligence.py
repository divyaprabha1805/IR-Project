import streamlit as st
from PIL import Image
import os
import sys
import time
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.newspaper_intel.classifier import load_classifier, classify_image
from core.newspaper_intel.ocr_engine import load_ocr_reader, extract_text
from core.newspaper_intel.ner_engine import load_ner_model, extract_entities
from core.newspaper_intel.retriever import load_retriever, retrieve_articles
from core.newspaper_intel.generator import load_generator, generate_summary, generate_explanation
from core.newspaper_intel.metrics import compute_all_metrics
from core.vlm import load_vlm_model, image_analysis

st.set_page_config(
    page_title="Newspaper Intelligence Module",
    page_icon="Newspaper",
    layout="wide",
)

# ── Premium CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.hero-title {
    font-size: 42px; font-weight: 900;
    background: -webkit-linear-gradient(135deg, #c94b4b, #4b134f);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.hero-sub { font-size: 15px; color: #888; margin-top: -6px; margin-bottom: 12px; }

.metric-card {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
    border: 1px solid #0f3460; border-radius: 12px;
    padding: 16px 18px; margin: 6px 0;
}
.metric-label { font-size: 11px; color: #7f8c8d; font-weight: 600; text-transform: uppercase; letter-spacing: 0.8px; }
.metric-value { font-size: 28px; font-weight: 800; color: #e94560; }
.metric-sub   { font-size: 12px; color: #95a5a6; }

.section-header {
    font-size: 20px; font-weight: 800; color: #000000;
    border-left: 5px solid #e94560; padding-left: 12px; margin: 22px 0 10px;
}
.result-box {
    background: #0d1117; border: 1px solid #2d333b;
    border-radius: 10px; padding: 14px; margin: 6px 0;
}
.tag {
    display: inline-block; background: #0f3460; color: #e2e2e2;
    border-radius: 20px; padding: 3px 12px; font-size: 12px;
    margin: 2px 3px;
}
div[data-testid="stMetricValue"] { font-size: 1.6rem !important; color: #e94560 !important; }
</style>
""", unsafe_allow_html=True)

# ── Header ───────────────────────────────────────────────────────────────────
st.markdown('<p class="hero-title">Newspaper Intelligence Module</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="hero-sub">Upload a newspaper image -- OCR extraction -> NER entity analysis -> '
    'Semantic retrieval -> Local AI summarization -> Full evaluation metrics.</p><hr>',
    unsafe_allow_html=True,
)

# ── Sidebar ──────────────────────────────────────────────────────────────────
st.sidebar.markdown("### Module Info")
st.sidebar.markdown("""
**Pipeline:**
- CLIP Image Classifier
- EasyOCR Text Extraction
- BERT NER Entity Extraction
- Sentence-Transformers + FAISS Retrieval
- FLAN-T5 Summary Generation
- Full Evaluation Metrics


""")
st.sidebar.markdown("---")
top_k = st.sidebar.slider("Top-K Retrieved Articles", min_value=3, max_value=5, value=5)
# skip_classifier = st.sidebar.checkbox(
#     "Skip Image Type Check", value=False,
#     help="Force-run the newspaper pipeline regardless of image type."
# )

# ── Model Loading ────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_all_intel_models():
    clip_proc, clip_model = load_classifier()
    ocr_reader = load_ocr_reader()
    ner_pipe = load_ner_model()
    st_model, faiss_index, articles, embeddings = load_retriever()
    gen_pipe = load_generator()
    vlm_proc, vlm_model = load_vlm_model()
    return clip_proc, clip_model, ocr_reader, ner_pipe, st_model, faiss_index, articles, gen_pipe, vlm_proc, vlm_model

# ── Main Layout ──────────────────────────────────────────────────────────────
col_left, col_right = st.columns([1, 1.4], gap="large")

with col_left:
    st.markdown('<div class="section-header">Upload Newspaper Image</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader("Drop a newspaper photograph here", type=["png", "jpg", "jpeg"])
    image = None
    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Uploaded Image", width="stretch")

with col_right:
    run_btn = st.button("Analyze Newspaper", type="primary", use_container_width=True)

    if run_btn:
        if image is None:
            st.warning("Please upload a newspaper image first.")
            st.stop()

        with st.spinner("Loading AI models (first run may take ~60s)..."):
            clip_proc, clip_model, ocr_reader, ner_pipe, st_model, faiss_index, articles, gen_pipe, vlm_proc, vlm_model = load_all_intel_models()

        # ── Step 0: Image Classifier ─────────────────────────────────────────
        with st.status("Step 0: Detecting image type (CLIP)...", expanded=True) as step0:
            img_type, type_conf = classify_image(image, clip_proc, clip_model)
            st.info(
                f"**Detected type:** `{img_type}` — Confidence: `{type_conf*100:.1f}%`"
            )
            if img_type == "photo" and not skip_classifier:
                st.warning(
                    "This image looks like a general photograph rather than a newspaper. "
                    "For regular images, use the VQA++ main page. "
                    "Enable 'Skip Image Type Check' in the sidebar to force newspaper analysis."
                )
                step0.update(label="Image classified as non-newspaper.", state="error", expanded=True)
                st.stop()
            step0.update(label="Step 0 Complete -- Newspaper detected.", state="complete", expanded=False)

        # ── Step 1: Visual/Text Extraction ────────────────────────────────────
        is_photo = (img_type == "photo" and not skip_classifier)
        
        if is_photo:
            with st.status("Step 1: Visual Scene Analysis (BLIP)...", expanded=True) as step1:
                visual_caption = image_analysis(image, vlm_proc, vlm_model)
                st.info(f"**Visual Description:** {visual_caption}")
                # Mock a headline for the rest of the pipeline
                ocr_result = {
                    "headline": visual_caption,
                    "raw_text": visual_caption,
                    "body_text": visual_caption,
                    "word_count": len(visual_caption.split()),
                    "avg_confidence": 1.0
                }
                step1.update(label="Step 1 Complete -- Visual caption generated.", state="complete", expanded=False)
        else:
            with st.status("Step 1: Running OCR text extraction (EasyOCR)...", expanded=True) as step1:
                ocr_result = extract_text(image, ocr_reader)
                if not ocr_result["raw_text"].strip():
                    st.warning("No clear text found. Falling back to Visual Analysis...")
                    visual_caption = image_analysis(image, vlm_proc, vlm_model)
                    ocr_result = {
                        "headline": visual_caption,
                        "raw_text": visual_caption,
                        "body_text": visual_caption,
                        "word_count": len(visual_caption.split()),
                        "avg_confidence": 1.0
                    }
                    is_photo = True
                else:
                    st.success(f"**Extracted {ocr_result['word_count']} words** | Avg OCR Confidence: `{ocr_result['avg_confidence']*100:.1f}%`")
                    with st.expander("View Raw Extracted Text"):
                        st.text(ocr_result["raw_text"])
                    st.markdown(f"**Detected Headline:** *{ocr_result['headline']}*")
                step1.update(label="Step 1 Complete -- Content extracted.", state="complete", expanded=False)

        # ── Step 2: NER ───────────────────────────────────────────────────────
        with st.status("Step 2: Extracting named entities (BERT NER)...", expanded=True) as step2:
            # We run NER on raw text for scans OR caption for photos
            entities = extract_entities(ocr_result["raw_text"], ner_pipe)
            cols = st.columns(4)
            cols[0].markdown(f"**Organizations**\n\n" + " ".join(f'<span class="tag">{e}</span>' for e in entities["organization"]) or "_none_", unsafe_allow_html=True)
            cols[1].markdown(f"**Persons**\n\n" + " ".join(f'<span class="tag">{e}</span>' for e in entities["person"]) or "_none_", unsafe_allow_html=True)
            cols[2].markdown(f"**Locations**\n\n" + " ".join(f'<span class="tag">{e}</span>' for e in entities["location"]) or "_none_", unsafe_allow_html=True)
            cols[3].markdown(f"**Keywords**\n\n" + " ".join(f'<span class="tag">{e}</span>' for e in entities["keywords"][:5]) or "_none_", unsafe_allow_html=True)
            step2.update(label="Step 2 Complete -- Entities extracted.", state="complete", expanded=False)

        # ── Step 3: Retrieval ─────────────────────────────────────────────────
        from core.newspaper_intel.retriever import needs_online_fallback
        from core.newspaper_intel.online_retriever import hybrid_retrieve

        with st.status(f"Step 3: Universal hybrid retrieval...", expanded=True) as step3:
            # IMPROVED QUERY: Use Headline + Entities + Snippet of entire text
            text_snippet = ocr_result["raw_text"][:300] if not is_photo else ""
            query = f"{ocr_result['headline']} {' '.join(entities['keywords'])} {text_snippet}"
            
            local_results = retrieve_articles(query, st_model, faiss_index, articles, top_k=top_k)
            
            wants_fallback = needs_online_fallback(local_results)
            if wants_fallback:
                st.info("Local similarity low. Triggering DuckDuckGo online fallback...")
            
            results = hybrid_retrieve(query, local_results, wants_fallback)
            
            best = results[0] if results else None
            if not best:
                st.error("No matching articles found in any source.")
                step3.update(label="Retrieval failed.", state="error", expanded=True)
                st.stop()
            
            best_match_src = "Local" if best.get("retrieval_source") == "local" else "Online"
            st.success(f"**Best Match ({best_match_src}):** {best['headline']}")
            step3.update(label="Step 3 Complete -- Articles retrieved.", state="complete", expanded=False)

        # ── Step 4: Generation ────────────────────────────────────────────────
        with st.status("Step 4: Generating historical summary (FLAN-T5)...", expanded=True) as step4:
            summary = generate_summary(gen_pipe, ocr_result["headline"], best["content"], ocr_result["body_text"])
            step4.update(label="Step 4 Complete -- Summary generated.", state="complete", expanded=False)

        # ── Step 5: Metrics ───────────────────────────────────────────────────
        with st.status("Step 5: Computing evaluation metrics...", expanded=True) as step5:
            # We only compute full semantic metrics for local matches
            metrics = compute_all_metrics(ocr_result, [r for r in results if r.get('retrieval_source')=='local'], summary, st_model)
            step5.update(label="Step 5 Complete -- Metrics computed.", state="complete", expanded=False)

        st.markdown("---")

        # ═══════════════ RESULTS PANEL ═══════════════════════════════════════
        st.markdown("## Analysis Results")

        # ── Publication info ──────────────────────────────────────────────────
        pub_a, pub_b, pub_c = st.columns(3)
        source_label = "Local Dataset" if best.get("retrieval_source") == "local" else "Online Fallback"
        pub_a.metric("Newspaper", best.get("source", "Unknown"), delta=source_label)
        pub_b.metric("Date", best.get("date", "Unknown"))
        
        # Hide score if it's an online result
        score_val = f"{best['similarity_score']*100:.1f}%" if best.get("retrieval_source") == "local" else "N/A"
        pub_c.metric("Match Score", score_val)

        st.markdown(f"### Headline\n> *{ocr_result['headline'] or best['headline']}*")

        if entities["organization"]:
            st.markdown(f"**Identified Publisher:** {', '.join(entities['organization'][:2])}")

        # ── Summary ──────────────────────────────────────────────────────────
        st.markdown('<div class="section-header">AI-Generated Summary</div>', unsafe_allow_html=True)
        st.info(summary)

        # ── Related articles ──────────────────────────────────────────────────
        st.markdown('<div class="section-header">Related Articles (Hybrid Results)</div>', unsafe_allow_html=True)
        for i, art in enumerate(results):
            is_local = art.get("retrieval_source") == "local"
            source_type = "Local" if is_local else "Online"
            with st.expander(
                f"{source_type} | {art['headline']} -- {art['source']} | Score: {art['similarity_score']:.3f}" if is_local else
                f"{source_type} | {art['headline']} -- {art['source']} (Direct Match)",
                expanded=(i == 0),
            ):
                st.write(art["content"])

        # ── Evaluation metrics dashboard ──────────────────────────────────────
        st.markdown('<div class="section-header">📊 Evaluation Metrics</div>', unsafe_allow_html=True)

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric(
            "OCR Confidence",
            f"{metrics['ocr_confidence']['percentage']}%",
            delta=metrics['ocr_confidence']['level'],
        )
        m2.metric(
            "Top-1 Similarity",
            f"{metrics['retrieval']['top1_score']:.3f}",
        )
        m3.metric(
            "Recall@5",
            f"{metrics['retrieval']['recall_at_k']:.2f}",
        )
        m4.metric(
            "ROUGE-L",
            f"{metrics['rouge']['rougeL']:.4f}",
        )
        m5.metric(
            "Cosine Sim",
            f"{metrics['cosine_similarity']:.4f}",
        )

        # Detailed metrics table
        metrics_df = pd.DataFrame([
            {"Metric": "OCR Confidence", "Value": f"{metrics['ocr_confidence']['percentage']}%", "Level": metrics['ocr_confidence']['level']},
            {"Metric": "Top-1 Accuracy (Sim Score)", "Value": f"{metrics['retrieval']['top1_score']:.4f}", "Level": "Higher is better"},
            {"Metric": "Recall@5 (threshold=0.3)", "Value": f"{metrics['retrieval']['recall_at_k']:.4f}", "Level": "Fraction of results above threshold"},
            {"Metric": "Avg Retrieval Similarity", "Value": f"{metrics['retrieval']['avg_similarity']:.4f}", "Level": "Across top-k"},
            {"Metric": "Headline Cosine Similarity", "Value": f"{metrics['cosine_similarity']:.4f}", "Level": "OCR headline vs matched headline"},
            {"Metric": "ROUGE-1", "Value": f"{metrics['rouge']['rouge1']:.4f}", "Level": "Unigram overlap"},
            {"Metric": "ROUGE-2", "Value": f"{metrics['rouge']['rouge2']:.4f}", "Level": "Bigram overlap"},
            {"Metric": "ROUGE-L", "Value": f"{metrics['rouge']['rougeL']:.4f}", "Level": "Longest common subsequence"},
            {"Metric": "BLEU", "Value": f"{metrics['bleu']:.4f}", "Level": "Translation quality proxy"},
        ])
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)
