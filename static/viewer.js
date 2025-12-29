const params = new URLSearchParams(window.location.search);

const file = params.get("file");
const pageNumber = parseInt(params.get("page")) || 1;
const sessionId = params.get("session_id");
const highlight = params.get("highlight") === "true";

// Bounding box from backend (pdfplumber space: TOP-LEFT)
const x0 = parseFloat(params.get("x0"));
const y0 = parseFloat(params.get("y0"));
const x1 = parseFloat(params.get("x1"));
const y1 = parseFloat(params.get("y1"));

if (!file || !sessionId) {
  document.body.innerHTML = "<h2 style='color:white'>Missing parameters</h2>";
  throw new Error("Missing required parameters");
}

// PDF.js worker
pdfjsLib.GlobalWorkerOptions.workerSrc =
  "https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf.worker.min.js";

const pdfUrl = `/viewer/pdf?file=${encodeURIComponent(file)}&session_id=${sessionId}`;

const canvas = document.getElementById("pdf-canvas");
const ctx = canvas.getContext("2d");
const viewer = document.getElementById("viewer");

function clearHighlights() {
  document.querySelectorAll(".highlight").forEach(el => el.remove());
}

pdfjsLib.getDocument(pdfUrl).promise
  .then(pdf => pdf.getPage(pageNumber))
  .then(page => {
    const scale = 1.5;
    const viewport = page.getViewport({ scale });

    canvas.width = viewport.width;
    canvas.height = viewport.height;

    return page.render({ canvasContext: ctx, viewport }).promise.then(() => {
      const loading = document.getElementById("loading");
      if (loading) loading.style.display = "none";

      clearHighlights();

      if (
        !highlight ||
        [x0, y0, x1, y1].some(v => Number.isNaN(v))
      ) {
        return;
      }

      /**
       * ✅ CORRECT TRANSFORMATION
       * pdfplumber bbox → canvas
       * SAME ORIGIN (TOP-LEFT)
       * → ONLY SCALE
       */

      const left = Math.min(x0, x1) * scale;
      const top = Math.min(y0, y1) * scale;
      const width = Math.abs(x1 - x0) * scale;
      const height = Math.abs(y1 - y0) * scale;

      const safeLeft = Math.max(0, left);
      const safeTop = Math.max(0, top);
      const safeWidth = Math.min(width, viewport.width - safeLeft);
      const safeHeight = Math.min(height, viewport.height - safeTop);

      window.scrollTo({
        top: safeTop - 150,
        behavior: "smooth"
      });

      const div = document.createElement("div");
      div.className = "highlight";
      div.style.left = `${safeLeft}px`;
      div.style.top = `${safeTop}px`;
      div.style.width = `${safeWidth}px`;
      div.style.height = `${safeHeight}px`;

      viewer.appendChild(div);
    });
  })
  .catch(err => {
    console.error(err);
    document.body.innerHTML = `<pre style="color:white">${err}</pre>`;
  });
