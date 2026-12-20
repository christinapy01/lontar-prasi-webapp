// Set this to your deployed FastAPI backend URL, e.g. https://your-api.onrender.com
const API_BASE = (window.LONTAR_API_URL || "http://localhost:8000").replace(/\/$/, "");

const imageInput = document.getElementById("imageInput");
const preview = document.getElementById("preview");
const detectButton = document.getElementById("detectButton");
const confidence = document.getElementById("confidence");
const confValue = document.getElementById("confValue");
const attributeSelect = document.getElementById("attributeSelect");
let currentResult = null;

function toast(message) {
  const el = document.getElementById("toast");
  el.textContent = message;
  el.classList.add("show");
  setTimeout(() => el.classList.remove("show"), 3200);
}

async function checkApi() {
  const label = document.getElementById("apiStatus");
  const dot = document.querySelector(".status-dot");
  try {
    const response = await fetch(`${API_BASE}/health`);
    if (!response.ok) throw new Error("The API is not responding");
    label.textContent = "API connected";
    dot.classList.add("online");
  } catch {
    label.textContent = "API not connected";
    dot.classList.remove("online");
  }
}
checkApi();

confidence.addEventListener("input", () => confValue.textContent = Number(confidence.value).toFixed(2));

imageInput.addEventListener("change", () => {
  const file = imageInput.files[0];
  if (!file) return;
  if (!file.type.startsWith("image/")) return toast("Select an image file.");
  if (file.size > 15 * 1024 * 1024) return toast("Maximum image size is 15 MB.");
  preview.src = URL.createObjectURL(file);
  preview.hidden = false;
  document.getElementById("uploadTitle").textContent = file.name;
  document.getElementById("uploadHint").textContent = `${(file.size / 1024 / 1024).toFixed(2)} MB`;
  detectButton.disabled = false;
});

detectButton.addEventListener("click", async () => {
  const file = imageInput.files[0];
  if (!file) return toast("Select an image first.");
  const form = new FormData();
  form.append("image", file);
  form.append("confidence", confidence.value);
  form.append("image_size", document.getElementById("imageSize").value);
  detectButton.disabled = true;
  detectButton.innerHTML = "<span>Processing..</span><span>◌</span>";
  try {
    const response = await fetch(`${API_BASE}/detect`, { method: "POST", body: form });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Detection failed.");
    currentResult = data;
    document.getElementById("resultImage").innerHTML = `<img src="${data.annotated_image}" alt="YOLO Results">`;
    document.getElementById("objectCount").textContent = data.summary.object_count;
    document.getElementById("classCount").textContent = data.summary.unique_class_count;
    document.getElementById("resolution").textContent = `${data.summary.image_size}px`;
    document.getElementById("resultPill").textContent = "ANALISIS SELESAI";
    document.getElementById("tableCount").textContent = data.detections.length;
    renderTable(data.detections);
    renderClassOptions(data.unique_classes);
    toast(`Detection complete: ${data.summary.object_count} object found.`);
  } catch (error) {
    toast(error.message || "Unable to connect to the API.");
  } finally {
    detectButton.disabled = false;
    detectButton.innerHTML = "<span>Run Detection</span><span>→</span>";
  }
});

function renderTable(detections) {
  const body = document.getElementById("detectionRows");
  if (!detections.length) {
    body.innerHTML = '<tr><td colspan="3" class="table-empty">No objects detected.</td></tr>';
    return;
  }
  body.innerHTML = detections.map(d => `
    <tr>
      <td>${escapeHtml(d.metadata_class || d.model_class)}</td>
      <td>${escapeHtml(d.category || "Uncategorized")}</td>
      <td><span class="confidence-tag">${(d.confidence * 100).toFixed(1)}%</span></td>
    </tr>`).join("");
}

function renderClassOptions(classes) {
  attributeSelect.innerHTML = "";
  if (!classes.length) {
    attributeSelect.disabled = true;
    attributeSelect.innerHTML = '<option value="">No classes detected</option>';
    document.getElementById("metadataContent").innerHTML = '<div class="metadata-empty"><span>⌁</span><p>Tidak ada atribut yang terdeteksi pada gambar ini.</p></div>';
    return;
  }
  attributeSelect.disabled = false;
  classes.forEach((item, index) => {
    const option = document.createElement("option");
    option.value = item.model_class;
    option.textContent = `${item.metadata_class} · ${item.category || "Category not available"}`;
    attributeSelect.appendChild(option);
  });
  attributeSelect.value = classes[0].model_class;
  showMetadata(classes[0]);
}

attributeSelect.addEventListener("change", () => {
  const selected = currentResult?.unique_classes.find(x => x.model_class === attributeSelect.value);
  if (selected) showMetadata(selected);
});

function showMetadata(item) {
  const m = item.metadata;
  const root = document.getElementById("metadataContent");
  if (!m) {
    root.innerHTML = `<h3 class="meta-title">${escapeHtml(item.metadata_class)}</h3><p class="meta-status">Metadata is not available.</p>`;
    return;
  }
  const fields = [
    ["Epithets", m.Epithets],
    ["Description", m.description],
    ["Visual Characteristic", m.visual_characteristic],
    ["Cultural Context", m.cultural_context],
    ["Cultural Meaning", m.cultural_meaning],
    ["Associated Character", m.associated_character],
    ["Expert Validator", m.expert_validator],
    ["Reference", m.reference],
  ];
  root.innerHTML = `
    <h3 class="meta-title">
        ${escapeHtml(item.metadata_class)}
    </h3>

    <span class="category-chip">
        ${escapeHtml(item.category)}
    </span>

    ${fields.map(([label, value]) => `
        <div class="meta-block">
            <h3>${escapeHtml(label)}</h3>
            <p>${value ? escapeHtml(value) : "Information not available"}</p>
        </div>
    `).join("")}
`;
}

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, c => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#039;"
  }[c]));
}
