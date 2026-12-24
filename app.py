import requests
import streamlit as st

st.set_page_config(page_title="LeafLab • Leaf check", page_icon="🌿", layout="centered")
st.markdown("**🌿  LEAFLAB**   /   PLANT HEALTH")
st.title("Check a leaf")
st.write(
    "Tomato, potato or bell pepper · Photograph one leaf in daylight against a plain background."
)
photo = st.file_uploader("Leaf photo · up to 8 MB", ["jpg", "jpeg", "png", "webp"])
if photo:
    left, right = st.columns([2, 3])
    with left:
        st.image(photo)
    with right:
        advice = st.toggle("Include local Qwen care advice", True)
        if st.button("Check this leaf", type="primary"):
            with st.spinner("Checking the leaf…"):
                try:
                    r = requests.post(
                        "http://127.0.0.1:8000/predict",
                        params={"advice": advice},
                        files={"file": (photo.name, photo.getvalue())},
                        timeout=105,
                    )
                    if not r.ok:
                        st.error(r.json()["detail"])
                        st.stop()
                    data = r.json()
                except (requests.RequestException, ValueError):
                    st.error("Check the FastAPI server on port 8000 and try again.")
                    st.stop()
            if data["unsure"]:
                st.warning("Unsure. " + data["message"])
            else:
                st.caption(data["crop"].upper() + " • POSSIBLE MATCH")
                st.subheader(data["disease"].capitalize())
                st.metric("Model confidence", f"{data['confidence']:.1%}")
                st.metric(
                    "Estimated discoloration", f"{data['estimated_discoloration_pct']}%"
                )
                if "advice" in data:
                    st.caption(data["source"])
                    for k, title in zip(
                        ["description", "care", "prevention", "consult"],
                        ["Overview", "Care", "Prevention", "When to seek help"],
                    ):
                        st.markdown("**" + title + "**")
                        st.text(data["advice"][k])
st.divider()
st.caption(
    "Course prototype · Confidence may be misleading on unfamiliar images. Discoloration is a color estimate. Confirm any diagnosis and treatment with a local expert."
)
