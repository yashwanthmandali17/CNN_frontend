import streamlit as st
import numpy as np
import pandas as pd
import time
from PIL import Image
import io

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CNN MNIST Classifier",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Keras compat ──────────────────────────────────────────────────────────────
try:
    import keras
    from keras import callbacks as keras_callbacks
except ImportError:
    from tensorflow import keras
    from tensorflow.keras import callbacks as keras_callbacks

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
html, body, [data-testid="stAppViewContainer"] {
    background-color: #0f172a; color: #e2e8f0;
}
[data-testid="stSidebar"] {
    background-color: #1e293b;
    border-right: 1px solid #334155;
}
[data-testid="metric-container"] {
    background: linear-gradient(135deg,#1e293b,#0f172a);
    border: 1px solid #334155; border-radius: 12px; padding: 16px;
}
.stTabs [data-baseweb="tab-list"] {
    background:#1e293b; border-radius:10px; padding:4px; gap:4px;
}
.stTabs [data-baseweb="tab"] { border-radius:8px; color:#94a3b8; font-weight:500; }
.stTabs [aria-selected="true"] { background:#a855f7 !important; color:white !important; }
.stButton > button {
    background: linear-gradient(135deg,#a855f7,#7c3aed);
    color:white; border:none; border-radius:8px;
    padding:10px 28px; font-weight:600; font-size:15px;
    transition:all .2s; width:100%;
}
.stButton > button:hover {
    background: linear-gradient(135deg,#9333ea,#6d28d9);
    transform:translateY(-1px);
    box-shadow:0 4px 20px rgba(168,85,247,.4);
}
.pred-box {
    background: linear-gradient(135deg,#1e293b,#0f172a);
    border: 2px solid #a855f7; border-radius:16px;
    padding:28px; text-align:center; margin:16px 0;
}
.pred-digit {
    font-size:5rem; font-weight:900;
    background: linear-gradient(135deg,#a855f7,#22d3ee);
    -webkit-background-clip:text; -webkit-text-fill-color:transparent;
}
.pred-conf { font-size:1.2rem; color:#10b981; font-weight:600; margin-top:4px; }
.pred-label { font-size:.9rem; color:#64748b; margin-top:4px; }
.section-header {
    font-size:1.5rem; font-weight:700;
    margin-bottom:16px; padding-bottom:8px;
    border-bottom:2px solid #a855f7;
}
.info-banner {
    background:#1e293b; border-left:4px solid #a855f7;
    border-radius:0 8px 8px 0; padding:12px 16px;
    margin-bottom:16px; font-size:.9rem; color:#94a3b8;
}
.arch-block {
    border-radius:10px; padding:12px; text-align:center;
    margin:4px; font-size:.85rem;
}
</style>
""", unsafe_allow_html=True)

# ── Utils imports ─────────────────────────────────────────────────────────────
from utils.model_utils import (
    load_data, preprocess, build_model, get_callbacks,
    evaluate_model, save_artifacts, load_artifacts, artifacts_exist,
    preprocess_image, CLASS_NAMES, NUM_CLASSES,
)
from utils.plot_utils import (
    plot_history, plot_confusion_matrix, plot_class_metrics,
    plot_sample_grid, plot_prediction_bar, plot_misclassified,
    plot_conv_filters, plot_feature_maps,
)

# ── Session state ─────────────────────────────────────────────────────────────
for k, v in {
    "model": None, "history": None, "metrics": None,
    "X_test": None, "y_test_raw": None, "trained": False,
}.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ═══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## CNN Configuration")
    st.markdown("---")

    st.markdown("### Architecture")
    num_conv_blocks = st.slider("Conv Blocks",        1, 4, 2)
    base_filters    = st.select_slider("Base Filters", [16, 32, 64, 128], value=32)
    kernel_size     = st.select_slider("Kernel Size",  [3, 5, 7], value=3)
    dense_units     = st.select_slider("Dense Units",  [64, 128, 256, 512], value=128)
    use_batchnorm   = st.toggle("Batch Normalisation", value=True)

    st.markdown("### Regularisation")
    dropout_conv    = st.slider("Conv Dropout",   0.0, 0.5, 0.25, 0.05)
    dropout_dense   = st.slider("Dense Dropout",  0.0, 0.6, 0.5,  0.05)
    l2_reg = st.select_slider(
    "L2 Reg",
    options=[0.0, 1e-4, 1e-3, 1e-2],
    value=0.0
    )

    learning_rate = st.select_slider(
    "Learning Rate",
    options=[1e-4, 5e-4, 1e-3, 5e-3],
    value=1e-3
    )

    epochs = st.slider(
    "Max Epochs",
    min_value=5,
    max_value=50,
    value=20
    )

    batch_size = st.select_slider(
    "Batch Size",
    options=[32, 64, 128, 256],
    value=128
    )

    val_split = st.slider(
    "Validation Split",
    min_value=0.05,
    max_value=0.20,
    value=0.10,
    step=0.05
    )   

    st.caption(f"Validation Split: {val_split:.0%}")

    st.markdown("---")
    train_btn = st.button("Train CNN")

    if st.session_state.trained:
        st.success("Model trained!")
        m = st.session_state.metrics
        st.metric("Accuracy",   f"{m['accuracy']*100:.2f}%")
        st.metric("Top-2 Acc",  f"{m['top2_accuracy']*100:.2f}%")
        st.metric("Loss",       f"{m['loss']:.4f}")


# ═══════════════════════════════════════════════════════════════════════════════
#  HEADER
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("#  CNN MNIST Digit Classifier")
st.markdown(
    '<div class="info-banner">MNIST dataset · Convolutional Neural Network · '
    '10-class digit classification · 60,000 training images</div>',
    unsafe_allow_html=True,
)

tabs = st.tabs([
    "📊 Dataset",
    "🏋️ Train & Evaluate",
    "🔮 Predict",
    "🔬 Insights",
    "🏗️ Architecture",
])


# ═══════════════════════════════════════════════════════════════════════════════
#  TAB 1 — DATASET
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[0]:
    st.markdown('<div class="section-header">Dataset Overview</div>',
                unsafe_allow_html=True)

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Train Images", "60,000")
    col2.metric("Test Images",  "10,000")
    col3.metric("Image Size",   "28 × 28")
    col4.metric("Channels",     "1 (Grayscale)")
    col5.metric("Classes",      "10 (0–9)")

    st.markdown("#### What is MNIST?")
    st.markdown("""
The **MNIST** database (Modified National Institute of Standards and Technology) is one of the
most famous benchmarks in machine learning. It contains **70,000 grayscale images** of
handwritten digits (0–9), each 28×28 pixels. It was collected from Census Bureau employees
and high-school students.
    """)

    st.markdown("#### Sample Images from Each Class")
    with st.spinner("Loading dataset…"):
        X_train_raw, y_train_raw, X_test_raw, y_test_raw = load_data()

    fig_grid = plot_sample_grid(X_train_raw, y_train_raw, n=40)
    st.pyplot(fig_grid)

    st.markdown("#### Class Distribution")
    import plotly.graph_objects as go
    unique, counts = np.unique(y_train_raw, return_counts=True)
    fig_dist = go.Figure(go.Bar(
        x=[str(u) for u in unique], y=counts,
        marker=dict(
            color=counts,
            colorscale=[[0, "#4c1d95"], [1, "#a855f7"]],
        ),
        text=counts, textposition="outside",
    ))
    fig_dist.update_layout(
        paper_bgcolor="#1e293b", plot_bgcolor="#1e293b",
        font=dict(color="#e2e8f0"), height=360,
        title=dict(text="Training Samples per Class", font=dict(color="#e2e8f0")),
        xaxis=dict(title="Digit", gridcolor="#334155"),
        yaxis=dict(title="Count", gridcolor="#334155"),
        margin=dict(l=40, r=20, t=50, b=40),
    )
    st.plotly_chart(fig_dist, use_container_width=True)

    st.markdown("#### Pixel Intensity Statistics per Class")
    stats = []
    for digit in range(10):
        imgs = X_train_raw[y_train_raw == digit].astype(float)
        stats.append({
            "Digit": str(digit),
            "Count": len(imgs),
            "Mean Intensity": f"{imgs.mean():.2f}",
            "Std Intensity":  f"{imgs.std():.2f}",
            "Min": int(imgs.min()),
            "Max": int(imgs.max()),
        })
    st.dataframe(pd.DataFrame(stats), use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  TAB 2 — TRAIN & EVALUATE
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[1]:
    st.markdown('<div class="section-header">Model Training & Evaluation</div>',
                unsafe_allow_html=True)

    # ── Train ──
    if train_btn:
        with st.spinner("Loading & preprocessing data…"):
            X_tr_raw, y_tr_raw, X_te_raw, y_te_raw = load_data()
            X_tr, y_tr, X_te, y_te = preprocess(X_tr_raw, y_tr_raw, X_te_raw, y_te_raw)

        with st.spinner("Building model…"):
            model = build_model(
                num_conv_blocks=num_conv_blocks,
                base_filters=base_filters,
                kernel_size=kernel_size,
                use_batchnorm=use_batchnorm,
                dropout_conv=dropout_conv,
                dropout_dense=dropout_dense,
                dense_units=dense_units,
                learning_rate=learning_rate,
                l2_reg=l2_reg,
            )

        prog   = st.progress(0, text="Starting training…")
        status = st.empty()
        start  = time.time()

        class StreamlitCB(keras_callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                pct = int((epoch + 1) / epochs * 100)
                prog.progress(pct,
                    text=f"Epoch {epoch+1}/{epochs}  "
                         f"loss={logs.get('loss',0):.4f}  "
                         f"acc={logs.get('accuracy',0)*100:.2f}%  "
                         f"val_acc={logs.get('val_accuracy',0)*100:.2f}%")

        cb_list = get_callbacks(patience=8) + [StreamlitCB()]

        history = model.fit(
            X_tr, y_tr,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=val_split,
            callbacks=cb_list,
            verbose=0,
        )

        prog.progress(100, text="Training complete ✅")
        elapsed = time.time() - start

        metrics = evaluate_model(model, X_te, y_te, y_te_raw)
        save_artifacts(model, history)

        st.session_state.update({
            "model":     model,
            "history":   history.history,
            "metrics":   metrics,
            "X_test":    X_te,
            "y_test_raw": y_te_raw,
            "trained":   True,
        })
        status.success(
            f"Done in {elapsed:.1f}s  |  "
            f"Best val_acc: {max(history.history['val_accuracy'])*100:.2f}%  |  "
            f"Epochs run: {len(history.history['loss'])}"
        )

    # ── Results ──
    if st.session_state.trained:
        m = st.session_state.metrics

        st.markdown("#### Test-Set Metrics")
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("Accuracy",      f"{m['accuracy']*100:.2f}%")
        mc2.metric("Top-2 Accuracy", f"{m['top2_accuracy']*100:.2f}%")
        mc3.metric("Loss",           f"{m['loss']:.4f}")
        mc4.metric("Error Rate",     f"{(1-m['accuracy'])*100:.2f}%")

        st.markdown("#### Training History")
        st.plotly_chart(plot_history(st.session_state.history),
                        use_container_width=True)

        st.markdown("#### Confusion Matrix")
        st.plotly_chart(
            plot_confusion_matrix(m["confusion_matrix"], CLASS_NAMES),
            use_container_width=True,
        )

        st.markdown("#### Per-Class Metrics")
        st.plotly_chart(
            plot_class_metrics(m["report"], CLASS_NAMES),
            use_container_width=True,
        )

        st.markdown("#### Full Classification Report")
        report_df = pd.DataFrame(m["report"]).T.drop(
            columns=["support"], errors="ignore"
        ).round(4)
        st.dataframe(report_df.style.background_gradient(
            cmap="Purples", subset=["precision", "recall", "f1-score"]
        ), use_container_width=True)

        st.markdown("#### Misclassified Examples")
        fig_mis = plot_misclassified(
            st.session_state.X_test,
            st.session_state.y_test_raw,
            m["y_pred"], n=20,
        )
        st.pyplot(fig_mis)

    elif not train_btn:
        # Try to load saved model
        if artifacts_exist():
            with st.spinner("Loading saved model…"):
                model, hist = load_artifacts()
                X_tr_raw, y_tr_raw, X_te_raw, y_te_raw = load_data()
                _, _, X_te, y_te = preprocess(X_tr_raw, y_tr_raw, X_te_raw, y_te_raw)
                metrics = evaluate_model(model, X_te, y_te, y_te_raw)
                st.session_state.update({
                    "model": model, "history": hist,
                    "metrics": metrics, "X_test": X_te,
                    "y_test_raw": y_te_raw, "trained": True,
                })
            st.rerun()
        else:
            st.info("👈 Configure your CNN in the sidebar and click **Train CNN** to begin.")


# ═══════════════════════════════════════════════════════════════════════════════
#  TAB 3 — PREDICT
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[2]:
    st.markdown('<div class="section-header">Predict Handwritten Digit</div>',
                unsafe_allow_html=True)

    if not st.session_state.trained:
        st.warning("Train a model first (or a saved model will be auto-loaded).")
    else:
        col_up, col_res = st.columns([1, 1])

        with col_up:
            st.markdown("#### Upload Your Digit Image")
            st.markdown(
                "Upload any image containing a handwritten digit. "
                "Works best with **white digit on dark background** (like MNIST), "
                "but also handles inverted images automatically."
            )
            uploaded = st.file_uploader(
                "Choose an image…", type=["png", "jpg", "jpeg", "bmp", "webp"],
                key="predict_upload",
            )

            if uploaded:
                pil_img = Image.open(uploaded).convert("RGB")
                st.image(pil_img, caption="Uploaded Image", use_column_width=True)

        with col_res:
            if uploaded:
                st.markdown("#### Prediction Result")
                img_array = np.array(pil_img)
                processed = preprocess_image(img_array)
                probs = st.session_state.model.predict(processed, verbose=0)[0]
                pred_class = int(np.argmax(probs))
                confidence = float(probs[pred_class])

                # Top prediction box
                st.markdown(
                    f'<div class="pred-box">'
                    f'<div class="pred-label">Predicted Digit</div>'
                    f'<div class="pred-digit">{pred_class}</div>'
                    f'<div class="pred-conf">Confidence: {confidence*100:.2f}%</div>'
                    f'<div class="pred-label">"{CLASS_NAMES[pred_class]}"</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

                # Top-3 predictions
                top3_idx  = np.argsort(probs)[::-1][:3]
                st.markdown("**Top 3 Predictions**")
                for rank, idx in enumerate(top3_idx, 1):
                    bar_pct = int(probs[idx] * 100)
                    color   = "#10b981" if rank == 1 else "#64748b"
                    st.markdown(
                        f"**#{rank}  Digit {idx}**  "
                        f"— {probs[idx]*100:.2f}%"
                    )
                    st.progress(bar_pct)

                # Processed 28×28 preview
                st.markdown("**Processed Input (28×28)**")
                st.image(
                    (processed[0, :, :, 0] * 255).astype(np.uint8),
                    width=140,
                    caption="What the CNN sees",
                )

        # Full probability chart below
        if uploaded:
            st.markdown("#### Full Confidence Distribution")
            st.plotly_chart(
                plot_prediction_bar(probs, CLASS_NAMES),
                use_container_width=True,
            )

        # ── Batch predict ──
        st.markdown("---")
        st.markdown("#### Batch Prediction (Multiple Images)")
        batch_files = st.file_uploader(
            "Upload multiple digit images",
            type=["png", "jpg", "jpeg", "bmp"],
            accept_multiple_files=True,
            key="batch_upload",
        )
        if batch_files:
            results = []
            cols_b  = st.columns(min(len(batch_files), 5))
            for i, f in enumerate(batch_files):
                pil  = Image.open(f).convert("RGB")
                arr  = np.array(pil)
                proc = preprocess_image(arr)
                prb  = st.session_state.model.predict(proc, verbose=0)[0]
                pred = int(np.argmax(prb))
                conf = float(prb[pred])
                results.append({"Filename": f.name, "Prediction": pred,
                                 "Confidence": f"{conf*100:.2f}%"})
                with cols_b[i % 5]:
                    st.image(pil, caption=f"→ {pred} ({conf*100:.1f}%)", width=100)

            res_df = pd.DataFrame(results)
            st.dataframe(res_df, use_container_width=True, hide_index=True)
            csv = res_df.to_csv(index=False).encode()
            st.download_button("Download Results CSV", csv,
                               "batch_predictions.csv", "text/csv")

        # ── Test-set random samples ──
        st.markdown("---")
        st.markdown("#### Predict Random Test-Set Samples")
        if st.button("Show 10 Random Predictions"):
            X_te  = st.session_state.X_test
            y_raw = st.session_state.y_test_raw
            idx   = np.random.choice(len(X_te), 10, replace=False)
            cols  = st.columns(10)
            for col, i in zip(cols, idx):
                prob_i = st.session_state.model.predict(
                    X_te[i:i+1], verbose=0
                )[0]
                p = int(np.argmax(prob_i))
                correct = p == y_raw[i]
                color   = "🟢" if correct else "🔴"
                col.image(
                    (X_te[i, :, :, 0] * 255).astype(np.uint8),
                    width=60,
                    caption=f"{color} P:{p} A:{y_raw[i]}",
                )


# ═══════════════════════════════════════════════════════════════════════════════
#  TAB 4 — INSIGHTS
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[3]:
    st.markdown('<div class="section-header">Model Insights & Interpretability</div>',
                unsafe_allow_html=True)

    if not st.session_state.trained:
        st.warning(" Train a model first to see insights.")
    else:
        # Conv filter visualisation
        st.markdown("#### Learned Conv Filters (Layer 1)")
        fig_filters = plot_conv_filters(st.session_state.model)
        if fig_filters:
            st.pyplot(fig_filters)
            st.caption(
                "Each tile shows one learned filter from the first Conv2D layer. "
                "Brighter = higher activation. Filters learn edges, curves, and textures."
            )

        # Feature maps
        st.markdown("#### Feature Maps — What Layer 1 Sees")
        X_te   = st.session_state.X_test
        y_raw  = st.session_state.y_test_raw
        sample = X_te[np.where(y_raw == 5)[0][0]:np.where(y_raw == 5)[0][0]+1]
        fig_fm = plot_feature_maps(st.session_state.model, sample)
        if fig_fm:
            st.pyplot(fig_fm)
            st.caption("Each tile is one channel's activation after the first Conv layer for digit '5'.")

        # Confidence analysis
        st.markdown("#### Confidence Distribution on Test Set")
        y_prob  = st.session_state.metrics["y_prob"]
        y_pred  = st.session_state.metrics["y_pred"]
        y_true  = st.session_state.y_test_raw
        max_conf = y_prob.max(axis=1)

        import plotly.graph_objects as go
        correct_conf   = max_conf[y_pred == y_true]
        incorrect_conf = max_conf[y_pred != y_true]
        fig_conf = go.Figure()
        fig_conf.add_trace(go.Histogram(
            x=correct_conf,   name="Correct",   nbinsx=50,
            marker_color="#10b981", opacity=0.7,
        ))
        fig_conf.add_trace(go.Histogram(
            x=incorrect_conf, name="Incorrect", nbinsx=50,
            marker_color="#ef4444", opacity=0.7,
        ))
        fig_conf.update_layout(
            barmode="overlay",
            paper_bgcolor="#1e293b", plot_bgcolor="#1e293b",
            font=dict(color="#e2e8f0"), height=360,
            title=dict(text="Prediction Confidence: Correct vs Incorrect",
                       font=dict(color="#e2e8f0")),
            xaxis=dict(title="Max Confidence", gridcolor="#334155"),
            yaxis=dict(title="Count",          gridcolor="#334155"),
            margin=dict(l=40, r=20, t=50, b=40),
        )
        st.plotly_chart(fig_conf, use_container_width=True)
        st.caption(
            "Well-calibrated models show high confidence on correct predictions "
            "and lower (spread) confidence on mistakes."
        )

        # Per-class accuracy bar
        st.markdown("#### Per-Class Accuracy")
        per_class_acc = []
        for digit in range(10):
            mask = y_true == digit
            acc  = (y_pred[mask] == y_true[mask]).mean() * 100
            per_class_acc.append(acc)

        fig_pca = go.Figure(go.Bar(
            x=CLASS_NAMES, y=per_class_acc,
            text=[f"{a:.1f}%" for a in per_class_acc],
            textposition="outside",
            marker=dict(
                color=per_class_acc,
                colorscale=[[0, "#4c1d95"], [1, "#a855f7"]],
            ),
        ))
        fig_pca.update_layout(
            paper_bgcolor="#1e293b", plot_bgcolor="#1e293b",
            font=dict(color="#e2e8f0"), height=360,
            title=dict(text="Accuracy per Digit Class (%)", font=dict(color="#e2e8f0")),
            xaxis=dict(title="Digit",    gridcolor="#334155"),
            yaxis=dict(title="Accuracy %", gridcolor="#334155", range=[90, 101]),
            margin=dict(l=40, r=20, t=50, b=40),
        )
        st.plotly_chart(fig_pca, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  TAB 5 — ARCHITECTURE
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[4]:
    st.markdown('<div class="section-header">CNN Architecture</div>',
                unsafe_allow_html=True)

    # Visual architecture diagram
    st.markdown("#### Network Flow Diagram")

    blocks = ["Input\n28×28×1"]
    for b in range(num_conv_blocks):
        f = base_filters * (2 ** b)
        blocks.append(f"Conv Block {b+1}\n{f} filters × 2")
        blocks.append(f"MaxPool2D\n÷2 spatial")
        if dropout_conv > 0:
            blocks.append(f"Dropout\n{dropout_conv:.0%}")

    blocks += [
        "GlobalAvgPool2D",
        f"Dense\n{dense_units} units",
        f"Dropout\n{dropout_dense:.0%}" if dropout_dense > 0 else None,
        "Softmax\n10 classes",
    ]
    blocks = [b for b in blocks if b]

    colors = {
        "Input":       "#0369a1",
        "Conv Block":  "#7c3aed",
        "MaxPool":     "#0f766e",
        "Dropout":     "#92400e",
        "GlobalAvg":   "#065f46",
        "Dense":       "#1d4ed8",
        "Softmax":     "#166534",
    }

    def block_color(label):
        for key, col in colors.items():
            if key.lower() in label.lower().replace("\n", " "):
                return col
        return "#334155"

    cols_arch = st.columns(len(blocks))
    for col, block in zip(cols_arch, blocks):
        lines = block.split("\n")
        col.markdown(
            f'<div class="arch-block" style="background:{block_color(block)}20;'
            f'border:2px solid {block_color(block)};color:#e2e8f0;">'
            f'<div style="font-weight:700;font-size:.8rem;color:{block_color(block)};">'
            f'{lines[0]}</div>'
            + (f'<div style="font-size:.7rem;color:#94a3b8;">{lines[1]}</div>' if len(lines) > 1 else "")
            + "</div>",
            unsafe_allow_html=True,
        )

    # Arrow indicator
    st.markdown(
        '<div style="text-align:center;font-size:1.5rem;color:#64748b;margin:8px 0;">↓ data flows left → right ↓</div>',
        unsafe_allow_html=True,
    )

    # Parameter table
    st.markdown("#### Architecture Details")
    arch_info = {
        "Input Shape":      f"(28, 28, 1)",
        "Conv Blocks":      num_conv_blocks,
        "Base Filters":     base_filters,
        f"Filters per block": " → ".join(
            [str(base_filters * 2**i) for i in range(num_conv_blocks)]
        ),
        "Kernel Size":      f"{kernel_size}×{kernel_size}",
        "Batch Norm":       "Yes" if use_batchnorm else "No",
        "Conv Dropout":     f"{dropout_conv:.0%}",
        "Pooling":          "MaxPooling2D (2×2)",
        "Global Pooling":   "GlobalAveragePooling2D",
        "Dense Units":      dense_units,
        "Dense Dropout":    f"{dropout_dense:.0%}",
        "L2 Regularisation": f"{l2_reg:.0e}" if l2_reg > 0 else "None",
        "Output":           "Softmax (10 classes)",
        "Optimiser":        "Adam",
        "Learning Rate":    learning_rate,
        "Loss":             "Categorical Cross-Entropy",
    }
    arch_df = pd.DataFrame(list(arch_info.items()), columns=["Parameter", "Value"])
    st.dataframe(arch_df, use_container_width=True, hide_index=True)

    # Model summary (if trained)
    if st.session_state.trained:
        st.markdown("#### Keras Model Summary")
        buf = io.StringIO()
        st.session_state.model.summary(print_fn=lambda x: buf.write(x + "\n"))
        st.code(buf.getvalue(), language="text")

        total_params = st.session_state.model.count_params()
        st.metric("Total Parameters", f"{total_params:,}")
