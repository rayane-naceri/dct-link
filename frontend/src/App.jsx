import { useState, useMemo, useEffect } from "react";
import {
  Home as HomeIcon,
  Sliders,
  Cpu,
  Workflow,
  BarChart3,
  FileCode2,
  Play,
  Sparkles,
  Zap,
  ShieldCheck,
  ArrowRight,
  UploadCloud,
  Download,
  MoveHorizontal,
  CheckCircle2,
  Layers,
  Lock,
  Eye,
  Code2,
  Server,
  Box,
  Volume2,
  Film,
  Activity,
  Terminal,
  Grid,
} from "lucide-react";

const API_BASE = "https://dct-link-api.onrender.com";
const apiUrl = (url) =>
  url?.startsWith("http") ? url : `${API_BASE}${url || ""}`;

const fetchWithRetry = async (url, options, retries = 8, delay = 5000) => {
  let lastError;
  for (let i = 0; i < retries; i++) {
    try {
      const res = await fetch(url, options);
      return res;
    } catch (err) {
      lastError = err;
      if (i < retries - 1) {
        await new Promise((r) => setTimeout(r, delay));
      }
    }
  }
  throw lastError;
};

const BLOCK_PRESETS = {
  gradient: {
    name: "Dégradé Doux",
    data: [
      [140, 144, 147, 150, 154, 158, 162, 166],
      [142, 146, 149, 153, 157, 161, 165, 169],
      [145, 148, 152, 156, 160, 164, 168, 172],
      [148, 151, 155, 159, 163, 167, 171, 175],
      [151, 155, 159, 163, 167, 171, 175, 179],
      [154, 158, 162, 166, 170, 174, 178, 182],
      [158, 162, 166, 170, 174, 178, 182, 186],
      [162, 166, 170, 174, 178, 182, 186, 190],
    ],
  },
  edges: {
    name: "Contours Nets",
    data: [
      [40, 42, 45, 220, 225, 222, 48, 44],
      [41, 44, 46, 222, 228, 224, 46, 42],
      [39, 43, 48, 219, 226, 221, 45, 41],
      [215, 218, 220, 230, 235, 228, 218, 215],
      [218, 221, 224, 232, 238, 230, 220, 217],
      [42, 45, 47, 221, 227, 223, 47, 43],
      [40, 42, 44, 218, 224, 220, 45, 41],
      [38, 41, 43, 216, 222, 219, 44, 40],
    ],
  },
  texture: {
    name: "Texture Complexe",
    data: [
      [140, 144, 147, 140, 140, 155, 179, 175],
      [144, 152, 140, 147, 140, 148, 167, 179],
      [152, 155, 136, 167, 163, 162, 152, 172],
      [168, 145, 156, 160, 152, 155, 136, 160],
      [162, 148, 156, 148, 140, 136, 147, 162],
      [147, 167, 140, 155, 155, 140, 136, 162],
      [136, 156, 123, 167, 162, 144, 140, 147],
      [148, 155, 136, 155, 152, 147, 147, 136],
    ],
  },
};

const BASE_QUANT_MATRIX = [
  [16, 11, 10, 16, 24, 40, 51, 61],
  [12, 12, 14, 19, 26, 58, 60, 55],
  [14, 13, 16, 24, 40, 57, 69, 56],
  [14, 17, 22, 29, 51, 87, 80, 62],
  [18, 22, 37, 56, 68, 109, 103, 77],
  [24, 35, 55, 64, 81, 104, 113, 92],
  [49, 64, 78, 87, 103, 121, 120, 101],
  [72, 92, 95, 98, 112, 100, 103, 99],
];

const ZIGZAG_ORDER = [
  [1, 2, 6, 7, 15, 16, 28, 29],
  [3, 5, 8, 14, 17, 27, 30, 43],
  [4, 9, 13, 18, 26, 31, 42, 44],
  [10, 12, 19, 25, 32, 41, 45, 54],
  [11, 20, 24, 33, 40, 46, 53, 55],
  [21, 23, 34, 39, 47, 52, 56, 61],
  [22, 35, 38, 48, 51, 57, 60, 62],
  [36, 37, 49, 50, 58, 59, 63, 64],
];

const alpha = (n) => (n === 0 ? 1 / Math.sqrt(2) : 1);
const dct8x8 = (block) =>
  Array.from({ length: 8 }, (_, u) =>
    Array.from({ length: 8 }, (_, v) => {
      let sum = 0;
      for (let x = 0; x < 8; x++)
        for (let y = 0; y < 8; y++) {
          sum +=
            (block[x][y] - 128) *
            Math.cos(((2 * x + 1) * u * Math.PI) / 16) *
            Math.cos(((2 * y + 1) * v * Math.PI) / 16);
        }
      return Math.round(0.25 * alpha(u) * alpha(v) * sum);
    }),
  );
const jpegQuantTable = (quality) => {
  const q = Math.max(1, Math.min(100, quality));
  if (q >= 100) return BASE_QUANT_MATRIX.map((row) => row.map(() => 1));
  const scale = q >= 50 ? 200 - 2 * q : Math.max(8, 5000 / q);
  return BASE_QUANT_MATRIX.map((row) =>
    row.map((value) => Math.max(1, Math.floor((value * scale + 50) / 100))),
  );
};
const inverseDct8x8 = (coeffs) =>
  Array.from({ length: 8 }, (_, x) =>
    Array.from({ length: 8 }, (_, y) => {
      let sum = 0;
      for (let u = 0; u < 8; u++)
        for (let v = 0; v < 8; v++) {
          sum +=
            alpha(u) *
            alpha(v) *
            coeffs[u][v] *
            Math.cos(((2 * x + 1) * u * Math.PI) / 16) *
            Math.cos(((2 * y + 1) * v * Math.PI) / 16);
        }
      return Math.max(0, Math.min(255, Math.round(0.25 * sum + 128)));
    }),
  );
const matrixToZigzag = (matrix) => {
  const ordered = Array(64).fill(0);
  ZIGZAG_ORDER.forEach((row, r) =>
    row.forEach((position, c) => {
      ordered[position - 1] = matrix[r][c];
    }),
  );
  return ordered;
};

const qualityLabel = (q) =>
  q >= 95
    ? "Quasi sans perte"
    : q >= 80
      ? "Très haute qualité"
      : q >= 60
        ? "Équilibré"
        : q >= 40
          ? "Compression forte"
          : "Compression extrême";

export default function App() {
  const [activeTab, setActiveTab] = useState("home");
  const [videoMissing, setVideoMissing] = useState(false);

  // Pre-warm: réveille le backend Render dès l'ouverture de la page
  useEffect(() => {
    const warmup = async () => {
      try {
        await fetch(`${API_BASE}/api/download-rom/warmup`, { method: "GET" });
      } catch (_) {}
    };
    warmup();
  }, []);

  const [studioFile, setStudioFile] = useState(null);
  const [studioQuality, setStudioQuality] = useState(80);
  const [studioLoading, setStudioLoading] = useState(false);
  const [studioResult, setStudioResult] = useState(null);
  const [studioError, setStudioError] = useState("");
  const [sliderPos, setSliderPos] = useState(50);

  const [labQuality, setLabQuality] = useState(80);
  const [selectedPreset, setSelectedPreset] = useState("texture");
  const [labImagePixels, setLabImagePixels] = useState(null);
  const [labImageMeta, setLabImageMeta] = useState(null);
  const [labImagePreview, setLabImagePreview] = useState("");
  const [labImageError, setLabImageError] = useState("");
  const [labBlockX, setLabBlockX] = useState(0);
  const [labBlockY, setLabBlockY] = useState(0);
  const [labActiveStep, setLabActiveStep] = useState(0);

  const handleLabImageUpload = async (file) => {
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      setLabImageError("Veuillez sélectionner un fichier image.");
      return;
    }
    try {
      setLabImageError("");
      const bitmap = await createImageBitmap(file);
      const originalWidth = bitmap.width;
      const originalHeight = bitmap.height;
      const scale = Math.min(1, 1200 / Math.max(originalWidth, originalHeight));
      const width = Math.max(8, Math.round(originalWidth * scale));
      const height = Math.max(8, Math.round(originalHeight * scale));
      const canvas = document.createElement("canvas");
      canvas.width = width;
      canvas.height = height;
      const context = canvas.getContext("2d", { willReadFrequently: true });
      context.drawImage(bitmap, 0, 0, width, height);
      const imageData = context.getImageData(0, 0, width, height).data;
      const gray = new Array(width * height);
      for (let i = 0, pixel = 0; i < imageData.length; i += 4, pixel++) {
        gray[pixel] = Math.max(
          0,
          Math.min(
            255,
            Math.round(
              0.299 * imageData[i] +
                0.587 * imageData[i + 1] +
                0.114 * imageData[i + 2],
            ),
          ),
        );
      }
      bitmap.close?.();
      setLabImagePixels(gray);
      setLabImageMeta({
        name: file.name,
        width,
        height,
        originalWidth,
        originalHeight,
      });
      setLabImagePreview(canvas.toDataURL("image/jpeg", 0.88));
      setLabBlockX(Math.floor((width - 8) / 2));
      setLabBlockY(Math.floor((height - 8) / 2));
      setLabActiveStep(0);
    } catch (error) {
      setLabImageError(
        `Impossible de lire cette image : ${error.message || "format non pris en charge"}`,
      );
    }
  };

  const clearLabImage = () => {
    setLabImagePixels(null);
    setLabImageMeta(null);
    setLabImagePreview("");
    setLabImageError("");
    setLabBlockX(0);
    setLabBlockY(0);
  };

  const [activeWorkStep, setActiveWorkStep] = useState(0);

  const navItems = [
    { id: "home", label: "01. Home", icon: HomeIcon },
    { id: "studio", label: "02. Compression Studio", icon: Sliders },
    { id: "lab", label: "03. DCT Laboratory", icon: Cpu },
    { id: "how", label: "04. How It Works", icon: Workflow },
    { id: "benchmark", label: "05. Benchmark", icon: BarChart3 },
    { id: "docs", label: "06. Documentation", icon: FileCode2 },
  ];

  const handleActivateEngine = async () => {
    if (!studioFile) {
      setStudioError(
        "Veuillez importer une image, une vidéo ou un fichier audio.",
      );
      return;
    }
    setStudioError("");
    setStudioLoading(true);

    const formData = new FormData();
    formData.append("file", studioFile);
    formData.append("quality", studioQuality);

    try {
      const res = await fetchWithRetry(`${API_BASE}/api/studio-compress`, {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Erreur serveur");
      setStudioResult(data);
      setSliderPos(50);
    } catch (err) {
      setStudioError(
        err.message === "Failed to fetch"
          ? "Le serveur Render est en cours de réveil (peut prendre 60-90s). Veuillez patienter et réessayer dans une minute."
          : err.message,
      );
    } finally {
      setStudioLoading(false);
    }
  };

  const currentBlock =
    labImagePixels && labImageMeta
      ? Array.from({ length: 8 }, (_, row) =>
          Array.from(
            { length: 8 },
            (_, col) =>
              labImagePixels[
                (labBlockY + row) * labImageMeta.width + labBlockX + col
              ],
          ),
        )
      : BLOCK_PRESETS[selectedPreset].data;

  const centeredBlock = useMemo(
    () => currentBlock.map((row) => row.map((v) => v - 128)),
    [currentBlock],
  );
  const dctRawMatrix = useMemo(() => dct8x8(currentBlock), [currentBlock]);
  const quantTable = useMemo(() => jpegQuantTable(labQuality), [labQuality]);
  const quantizedMatrix = useMemo(
    () =>
      dctRawMatrix.map((row, r) =>
        row.map((coeff, c) => Math.round(coeff / quantTable[r][c])),
      ),
    [dctRawMatrix, quantTable],
  );
  const dequantizedMatrix = useMemo(
    () =>
      quantizedMatrix.map((row, r) =>
        row.map((coeff, c) => coeff * quantTable[r][c]),
      ),
    [quantizedMatrix, quantTable],
  );
  const reconstructedBlock = useMemo(
    () => inverseDct8x8(dequantizedMatrix),
    [dequantizedMatrix],
  );
  const zigzagValues = useMemo(
    () => matrixToZigzag(quantizedMatrix),
    [quantizedMatrix],
  );
  const zeroCount = useMemo(
    () => quantizedMatrix.flat().filter((v) => v === 0).length,
    [quantizedMatrix],
  );

  const mse = useMemo(
    () =>
      currentBlock
        .flat()
        .reduce(
          (sum, value, i) =>
            sum + Math.pow(value - reconstructedBlock.flat()[i], 2),
          0,
        ) / 64,
    [currentBlock, reconstructedBlock],
  );
  const psnr = mse === 0 ? Infinity : 10 * Math.log10((255 * 255) / mse);

  const changedPixels = useMemo(
    () =>
      currentBlock
        .flat()
        .filter((v, i) => Math.abs(reconstructedBlock.flat()[i] - v) > 2)
        .length,
    [currentBlock, reconstructedBlock],
  );
  const maxDiff = useMemo(
    () =>
      Math.max(
        ...currentBlock
          .flat()
          .map((v, i) => Math.abs(reconstructedBlock.flat()[i] - v)),
      ),
    [currentBlock, reconstructedBlock],
  );

  const rlePairs = useMemo(() => {
    const pairs = [];
    let run = 0;
    for (let i = 0; i < zigzagValues.length; i++) {
      if (zigzagValues[i] === 0) run++;
      else {
        pairs.push({ run, value: zigzagValues[i], pos: i });
        run = 0;
      }
    }
    return pairs;
  }, [zigzagValues]);

  const labSteps = useMemo(
    () => [
      {
        key: "center",
        title: "1. Centrage des pixels",
        formula: "f'(x,y) = f(x,y) − 128",
        explanation:
          "La DCT est plus efficace autour de zéro. On soustrait 128 pour centrer la plage [0..255] sur [−128..127].",
        matrix: centeredBlock,
        kind: "centered",
      },
      {
        key: "dct",
        title: "2. Transformation DCT 2D",
        formula:
          "F(u,v) = ¼ C(u)C(v) Σₓ Σᵧ f'(x,y) cos((2x+1)uπ/16) cos((2y+1)vπ/16)",
        explanation:
          "La DCT concentre l'énergie dans les basses fréquences (coin supérieur gauche). C(0)=1/√2, C(k)=1 pour k>0.",
        matrix: dctRawMatrix,
        kind: "dct",
      },
      {
        key: "quant",
        title: "3. Quantification",
        formula: "Q(u,v) = round( F(u,v) / Table_Q(u,v) )",
        explanation:
          "On divise chaque coefficient par une valeur du tableau de quantification. Plus la qualité est basse, plus la table est grande, plus de coefficients deviennent nuls (compression forte).",
        matrix: quantizedMatrix,
        kind: "quant",
      },
      {
        key: "idct",
        title: "4. Reconstruction IDCT",
        formula: "f_rec(x,y) = ¼ Σᵤ Σᵥ C(u)C(v) F_Q(u,v) cos(...) + 128",
        explanation:
          "Après déquantification (F_Q = Q × Table_Q), la DCT inverse reconstruit les pixels. L'erreur visible correspond aux coefficients supprimés à l'étape 3.",
        matrix: reconstructedBlock,
        kind: "recon",
      },
    ],
    [centeredBlock, dctRawMatrix, quantizedMatrix, reconstructedBlock],
  );

  const currentLabStep = labSteps[labActiveStep];

  const workflowSteps = [
    {
      num: "01",
      title: "Entrée & Prétraitement",
      subtitle: "Espace YCrCb 4:2:0 & Découpage 8×8",
      desc: "Conversion colorimétrique RGB vers YCrCb (sous-échantillonnage 4:2:0 de la chrominance) puis découpage de la matrice en blocs de 8×8 pixels.",
      details:
        "Pour l'audio, découpage en fenêtres MDCT de 1024 échantillons avec recouvrement à 50% (Sine Window).",
      icon: Layers,
    },
    {
      num: "02",
      title: "Compression Native (.ROM v2)",
      subtitle: "DCT 2D + Delta P-Frames + MDCT",
      desc: "Application de la DCT 2D sur les images, prédiction temporelle (I-Frames & Delta P-Frames) sur la vidéo, et transformation MDCT sur l'audio.",
      details:
        "Tables de quantification séparées (Luminance Y vs Chrominance C) pour préserver la netteté visuelle.",
      icon: Cpu,
    },
    {
      num: "03",
      title: "Codage Entropique & Conteneur",
      subtitle: "Balayage Zig-Zag + RLE + Header ROM2",
      desc: "Réorganisation des coefficients via le parcours Zig-Zag, codage Run-Length Encoding (RLE) des zéros consécutifs et empaquetage dans le format .ROM.",
      details:
        "En-tête binaire évolutif de 28 octets (Magic ROM2, Version, Type, Dimensions et métadonnées MDCT).",
      icon: Lock,
    },
    {
      num: "04",
      title: "Décompression & Validation",
      subtitle: "IDCT / IMDCT & Métriques Objectives",
      desc: "Lecture de l'en-tête ROM2, décodage RLE, transformation inverse IDCT (image/vidéo) ou IMDCT/TDAC (audio) directement par le moteur DCT LINK.",
      details:
        "Validation objective systématique par PSNR (dB), SSIM et rapport Signal/Bruit Audio SNR (dB).",
      icon: Eye,
    },
  ];

  const liveReduction = studioResult ? studioResult.reduction_pct : 82;
  const benchmarkMetrics = [
    {
      label: "Taux de Compression (Réduction du poids)",
      romPct: liveReduction,
      romText: `${liveReduction}% de réduction (Codec Natif ROM v2)`,
      jpgPct: 45,
      jpgText: "45% (Standard)",
      pngPct: 18,
      pngText: "18% (Sans perte)",
    },
    {
      label: "Fidélité Visuelle & Sonore (PSNR / SSIM / SNR)",
      romPct: 94,
      romText: studioResult?.metrics?.psnr_db
        ? `PSNR ${studioResult.metrics.psnr_db} dB | SSIM ${studioResult.metrics.ssim}`
        : studioResult?.metrics?.audio_snr_db
          ? `Audio SNR : ${studioResult.metrics.audio_snr_db} dB`
          : "PSNR > 33.5 dB | SSIM 0.96 | SNR > 28 dB",
      jpgPct: 76,
      jpgText: "PSNR ~ 28.4 dB | Artefacts visibles",
      pngPct: 100,
      pngText: "Fidélité brute (Fichiers lourds)",
    },
    {
      label: "Efficacité de Codage Entropique (Zig-Zag + RLE)",
      romPct: 90,
      romText: "90%+ d'élimination des redondances",
      jpgPct: 60,
      jpgText: "60% (Huffman statique)",
      pngPct: 32,
      pngText: "32% (DEFLATE brut)",
    },
  ];

  return (
    <div style={styles.page}>
      <style>{`
        html, body, #root { width: 100%; min-height: 100%; margin: 0; }
        *, *::before, *::after { box-sizing: border-box; }
        body { overflow-x: hidden; }
        img, video, canvas { max-width: 100%; }
        @media (max-width: 1024px) {
          .dct-hero-grid { grid-template-columns: 1fr !important; gap: 28px !important; }
          .dct-features-grid { grid-template-columns: 1fr 1fr !important; }
          .dct-studio-grid { grid-template-columns: 1fr !important; }
          .dct-steps-grid { grid-template-columns: 1fr 1fr !important; }
          .dct-pipeline-grid { grid-template-columns: 1fr 1fr !important; }
          .dct-lab-grid { grid-template-columns: 1fr !important; }
          .dct-studio-metrics { grid-template-columns: 1fr 1fr !important; }
          .dct-bar-row { grid-template-columns: 1fr !important; gap: 6px !important; }
          .dct-nav-links { justify-content: flex-start !important; }
          .dct-pixel-grid { grid-template-columns: 1fr !important; }
        }
        @media (max-width: 680px) {
          .dct-hero-grid { grid-template-columns: 1fr !important; gap: 20px !important; }
          .dct-features-grid { grid-template-columns: 1fr !important; }
          .dct-steps-grid { grid-template-columns: 1fr !important; }
          .dct-pipeline-grid { grid-template-columns: 1fr !important; }
          .dct-studio-metrics { grid-template-columns: 1fr !important; }
          .dct-nav-top-row { flex-direction: column !important; align-items: flex-start !important; gap: 10px !important; }
          .dct-hero-title { font-size: 1.85rem !important; }
          .dct-section-title { font-size: 1.4rem !important; }
          .dct-footer { flex-direction: column !important; align-items: flex-start !important; }
          .dct-slider-wrapper { height: 240px !important; }
          .dct-matrix-cell { font-size: 0.55rem !important; }
          .dct-table { font-size: 0.78rem !important; }
          .dct-table th, .dct-table td { padding: 8px !important; }
          .dct-lab-upload-grid { grid-template-columns: 1fr !important; }
        }
      `}</style>

      <nav style={styles.navbar}>
        <div className="dct-nav-top-row" style={styles.navTopRow}>
          <div style={styles.brand} onClick={() => setActiveTab("home")}>
            <img
              src="https://studyinalgeria.dz/storage/Uploads/pages/20776/_logo_photo_1743262813.png"
              alt="Université de Saida Dr Moulay Tahar"
              style={styles.universityLogo}
            />
            <div style={styles.brandDivider} />
            <div style={styles.logoIcon}>DCT</div>
            <div>
              <span style={styles.brandTitle}>DCT LINK</span>
              <span style={styles.brandSub}>Algorithme .ROM v2</span>
            </div>
          </div>
          <button
            onClick={() => setActiveTab("studio")}
            style={styles.ctaSmall}
          >
            <Zap size={15} />
            <span>Ouvrir le Studio</span>
            <ArrowRight size={14} />
          </button>
        </div>
        <div className="dct-nav-links" style={styles.navLinks}>
          {navItems.map((item, index) => {
            const Icon = item.icon;
            const isActive = activeTab === item.id;
            const cleanLabel = item.label.replace(/^\d+\.\s*/, "");
            return (
              <button
                key={item.id}
                onClick={() => setActiveTab(item.id)}
                aria-current={isActive ? "page" : undefined}
                style={{
                  ...styles.navBtn,
                  color: isActive ? "#7dd3fc" : "#94a3b8",
                  background: isActive
                    ? "linear-gradient(180deg, rgba(14,165,233,.16), rgba(14,165,233,.035))"
                    : "transparent",
                  borderBottom: isActive
                    ? "2px solid #38bdf8"
                    : "2px solid transparent",
                }}
              >
                <span
                  style={{
                    ...styles.navNumber,
                    color: isActive ? "#38bdf8" : "#475569",
                  }}
                >
                  {String(index + 1).padStart(2, "0")}
                </span>
                <Icon size={17} strokeWidth={isActive ? 2.4 : 1.8} />
                <span>{cleanLabel}</span>
              </button>
            );
          })}
        </div>
      </nav>

      {activeTab === "home" && (
        <main style={styles.container}>
          <div className="dct-hero-grid" style={styles.heroGrid}>
            <div style={styles.heroContent}>
              <div style={styles.pillBadge}>
                <Sparkles size={14} color="#38bdf8" />
                <span>
                  Next-Gen Native Image, Video & Audio Codec (.ROM v2)
                </span>
              </div>
              <h1 className="dct-hero-title" style={styles.heroTitle}>
                La nouvelle ère de la compression native par{" "}
                <span style={styles.gradientText}>Algorithme .ROM v2</span>
              </h1>
              <p style={styles.heroDesc}>
                Une plateforme interactive dotée de son propre moteur de
                compression et décompression pour images, vidéos et audio :
                YCrCb 4:2:0, DCT 8×8, prédiction temporelle Inter-Trames, MDCT
                audio et codage entropique RLE dans un fichier .ROM unique.
              </p>
              <div style={styles.heroButtons}>
                <button
                  onClick={() => setActiveTab("studio")}
                  style={styles.primaryBtn}
                >
                  <span>Démarrer le Studio</span>
                  <ArrowRight size={18} />
                </button>
                <button
                  onClick={() => setActiveTab("lab")}
                  style={styles.secondaryBtn}
                >
                  <Play size={16} />
                  <span>Explorer le Laboratoire DCT</span>
                </button>
              </div>
              <div style={styles.authorsBox}>
                Préparé par <strong>Naceri Rayane</strong> &{" "}
                <strong>Nekrouf Oumaria</strong> — Faculté M.I.T | Spécialité :
                Télécommunications Avancées
              </div>
            </div>
            <div style={styles.videoFrameWrapper}>
              <div style={styles.videoHeader}>
                <div style={styles.dots}>
                  <span style={{ ...styles.dot, backgroundColor: "#ef4444" }} />
                  <span style={{ ...styles.dot, backgroundColor: "#f59e0b" }} />
                  <span style={{ ...styles.dot, backgroundColor: "#10b981" }} />
                </div>
                <span style={styles.videoBadge}>
                  ● LIVE PREVIEW — MOTEUR .ROM v2
                </span>
              </div>
              <div style={styles.videoContainer}>
                {!videoMissing ? (
                  <video
                    src="/intro.mp4"
                    autoPlay
                    loop
                    muted
                    playsInline
                    onError={() => setVideoMissing(true)}
                    style={styles.videoPlayer}
                  />
                ) : (
                  <div style={styles.videoFallback}>
                    <Cpu size={48} color="#38bdf8" />
                    <strong style={{ color: "#e2e8f0", marginTop: "12px" }}>
                      Visualisation du Moteur DCT 8×8
                    </strong>
                    <p
                      style={{
                        color: "#94a3b8",
                        fontSize: "0.82rem",
                        maxWidth: "320px",
                        textAlign: "center",
                      }}
                    >
                      Placez votre vidéo <code>intro.mp4</code> dans le dossier{" "}
                      <code>frontend/public/</code> pour lancer la lecture
                      automatique en boucle.
                    </p>
                  </div>
                )}
                <div style={styles.videoOverlay}>
                  <div>
                    <strong style={{ color: "#38bdf8", fontSize: "0.9rem" }}>
                      Pipeline Natif : YCrCb 4:2:0 → DCT / MDCT → Zig-Zag + RLE
                      → .ROM
                    </strong>
                    <p
                      style={{
                        margin: "2px 0 0 0",
                        fontSize: "0.78rem",
                        color: "#cbd5e1",
                      }}
                    >
                      Validation objective par PSNR, SSIM et Audio SNR (dB)
                    </p>
                  </div>
                </div>
              </div>
            </div>
          </div>

          <div className="dct-features-grid" style={styles.featuresGrid}>
            <div style={styles.featureCard}>
              <div style={styles.featureIconBox}>
                <Zap size={22} color="#38bdf8" />
              </div>
              <h3 style={styles.featureTitle}>
                Images &amp; Vidéo DCT + Delta
              </h3>
              <p style={styles.featureText}>
                Compression spatiale 8×8 avec sous-échantillonnage 4:2:0 et
                prédiction temporelle (I-Frames &amp; P-Frames) pour exploiter
                la redondance entre trames.
              </p>
            </div>
            <div style={styles.featureCard}>
              <div style={styles.featureIconBox}>
                <ShieldCheck size={22} color="#38bdf8" />
              </div>
              <h3 style={styles.featureTitle}>
                Audio Natif par MDCT &amp; Qualité Prouvée
              </h3>
              <p style={styles.featureText}>
                Transformation MDCT (fenêtre 1024 + TDAC) intégrée au conteneur
                .ROM avec vérification systématique par PSNR, SSIM et Audio SNR.
              </p>
            </div>
            <div style={styles.featureCard}>
              <div style={styles.featureIconBox}>
                <Cpu size={22} color="#38bdf8" />
              </div>
              <h3 style={styles.featureTitle}>Format Propriétaire .ROM v2</h3>
              <p style={styles.featureText}>
                Encapsulation binaire évolutive (Header ROM2 28 octets + Zig-Zag
                + RLE) entièrement décodable par DCT LINK lui-même.
              </p>
            </div>
          </div>

          <section style={{ ...styles.pipelineSection, marginTop: "34px" }}>
            <div style={styles.pipelineHeading}>
              <div>
                <span style={styles.sectionEyebrow}>
                  LE PROCESSUS EN UN COUP D’ŒIL
                </span>
                <h2
                  className="dct-section-title"
                  style={{ ...styles.sectionTitle, marginTop: "8px" }}
                >
                  Du fichier brut au conteneur .ROM v2
                </h2>
                <p style={styles.sectionSub}>
                  Explorez les étapes du traitement natif et découvrez ce que
                  fait le moteur à chaque phase.
                </p>
              </div>
              <button
                onClick={() => setActiveTab("how")}
                style={styles.textLinkBtn}
              >
                Voir les détails techniques <ArrowRight size={16} />
              </button>
            </div>
            <div className="dct-pipeline-grid" style={styles.pipelineGrid}>
              {workflowSteps.map((step, index) => {
                const StepIcon = step.icon;
                const selected = activeWorkStep === index;
                return (
                  <button
                    key={step.num}
                    type="button"
                    onClick={() => setActiveWorkStep(index)}
                    aria-pressed={selected}
                    style={{
                      ...styles.pipelineCard,
                      borderColor: selected
                        ? "rgba(56,189,248,.75)"
                        : "rgba(148,163,184,.14)",
                      background: selected
                        ? "linear-gradient(145deg, rgba(14,165,233,.17), rgba(15,23,42,.82))"
                        : "rgba(15,23,42,.62)",
                      boxShadow: selected
                        ? "0 12px 34px rgba(2,132,199,.14)"
                        : "none",
                    }}
                  >
                    <div style={styles.pipelineCardTop}>
                      <span style={styles.pipelineNumber}>{step.num}</span>
                      <span
                        style={{
                          ...styles.pipelineIcon,
                          color: selected ? "#7dd3fc" : "#94a3b8",
                        }}
                      >
                        <StepIcon size={20} />
                      </span>
                    </div>
                    <strong style={styles.pipelineTitle}>{step.title}</strong>
                    <span style={styles.pipelineSubtitle}>{step.subtitle}</span>
                    <span
                      style={{
                        ...styles.pipelineSelect,
                        color: selected ? "#7dd3fc" : "#64748b",
                      }}
                    >
                      {selected ? "Étape sélectionnée" : "Explorer l’étape"}
                    </span>
                  </button>
                );
              })}
            </div>
            <div style={styles.pipelineDetail}>
              <div style={styles.pipelinePulse} />
              <div style={{ minWidth: 0 }}>
                <strong style={{ color: "#e2e8f0" }}>
                  Étape {workflowSteps[activeWorkStep].num} —{" "}
                  {workflowSteps[activeWorkStep].title}
                </strong>
                <p
                  style={{
                    color: "#94a3b8",
                    lineHeight: 1.65,
                    margin: "6px 0 0",
                  }}
                >
                  {workflowSteps[activeWorkStep].desc}
                </p>
                <p
                  style={{
                    color: "#7dd3fc",
                    fontSize: ".86rem",
                    margin: "8px 0 0",
                  }}
                >
                  {workflowSteps[activeWorkStep].details}
                </p>
              </div>
            </div>
          </section>

          <div style={styles.quickActions}>
            <div>
              <span style={styles.sectionEyebrow}>PRÊT À ESSAYER ?</span>
              <h2
                className="dct-section-title"
                style={{
                  ...styles.sectionTitle,
                  fontSize: "1.45rem",
                  marginTop: "6px",
                }}
              >
                Passez de la théorie à la pratique
              </h2>
              <p style={styles.sectionSub}>
                Testez le codec natif .ROM v2, observez les matrices ou comparez
                les métriques objectives.
              </p>
            </div>
            <div style={styles.quickActionButtons}>
              <button
                onClick={() => setActiveTab("studio")}
                style={styles.primaryBtn}
              >
                <Zap size={17} /> Ouvrir le Studio
              </button>
              <button
                onClick={() => setActiveTab("benchmark")}
                style={styles.secondaryBtn}
              >
                <BarChart3 size={17} /> Voir le Benchmark
              </button>
            </div>
          </div>
        </main>
      )}

      {activeTab === "studio" && (
        <main style={styles.container}>
          <div style={{ marginBottom: "28px" }}>
            <h2 className="dct-section-title" style={styles.sectionTitle}>
              Studio de Compression Native :{" "}
              <span style={{ color: "#38bdf8" }}>
                Images, Vidéo &amp; Audio (.ROM)
              </span>
            </h2>
            <p style={styles.sectionSub}>
              Encodage et décodage autonomes par le moteur ROM v2 (DCT 8×8,
              Delta Frames, MDCT Audio) avec validation objective de la qualité.
            </p>
          </div>

          <div className="dct-studio-grid" style={styles.studioGrid}>
            <div style={styles.card}>
              <h3 style={styles.panelTitle}>1. Paramètres du Moteur</h3>

              <label style={styles.uploadZone}>
                <UploadCloud size={34} color="#38bdf8" />
                <span
                  style={{
                    fontWeight: "bold",
                    color: "#e2e8f0",
                    marginTop: "8px",
                  }}
                >
                  {studioFile
                    ? studioFile.name
                    : "Importer une image, vidéo ou audio"}
                </span>
                <span style={{ fontSize: "0.8rem", color: "#64748b" }}>
                  Images (PNG, JPG, WEBP) · Vidéos (MP4, MOV, MKV) · Audio (MP3,
                  WAV, M4A, AAC, FLAC, OGG)
                </span>
                <input
                  type="file"
                  accept="image/*,video/*,audio/*,.m4a,.aac,.flac,.ogg,.opus"
                  onChange={(e) => {
                    setStudioFile(e.target.files[0] || null);
                    setStudioResult(null);
                    setStudioError("");
                  }}
                  style={{ display: "none" }}
                />
              </label>

              <div style={{ margin: "20px 0" }}>
                <div
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    marginBottom: "8px",
                  }}
                >
                  <span style={{ fontSize: "0.85rem", color: "#94a3b8" }}>
                    Facteur de Qualité
                  </span>
                  <span style={{ fontWeight: "bold", color: "#38bdf8" }}>
                    {studioQuality}%
                  </span>
                </div>
                <input
                  type="range"
                  min="10"
                  max="100"
                  step="1"
                  value={studioQuality}
                  onChange={(e) => setStudioQuality(Number(e.target.value))}
                  style={{
                    width: "100%",
                    accentColor: "#0645e8",
                    cursor: "pointer",
                  }}
                />
                <div
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    color: "#64748b",
                    fontSize: ".7rem",
                    marginTop: "4px",
                  }}
                >
                  <span>Compression extrême</span>
                  <span style={{ color: "#38bdf8" }}>
                    {qualityLabel(studioQuality)}
                  </span>
                </div>
              </div>

              <button
                onClick={handleActivateEngine}
                disabled={studioLoading}
                style={{
                  ...styles.primaryBtn,
                  width: "100%",
                  justifyContent: "center",
                }}
              >
                <Zap size={18} />
                <span>
                  {studioLoading
                    ? "Encodage ROM v2 en cours..."
                    : "Activer le Moteur .ROM"}
                </span>
              </button>

              {studioError && <p style={styles.errorText}>{studioError}</p>}

              {studioResult && (
                <a
                  href={apiUrl(studioResult.download_url)}
                  download={
                    studioResult.rom_filename ||
                    studioResult.compressed_filename
                  }
                  style={styles.downloadBtn}
                >
                  <Download size={18} />
                  <span>
                    Extraire {studioResult.rom_filename || "fichier.rom"} (
                    {studioResult.rom_kb ?? studioResult.compressed_kb} KB)
                  </span>
                </a>
              )}
            </div>

            <div style={styles.card}>
              {!studioResult ? (
                <div style={styles.emptyViewer}>
                  <Sliders size={42} color="#334155" />
                  <p
                    style={{
                      color: "#64748b",
                      maxWidth: "380px",
                      textAlign: "center",
                    }}
                  >
                    Sélectionnez une image, une vidéo ou un fichier audio à
                    gauche puis cliquez sur{" "}
                    <strong style={{ color: "#38bdf8" }}>
                      &quot;Activer le Moteur .ROM&quot;
                    </strong>
                    .
                  </p>
                </div>
              ) : studioResult.media_type === "image" ? (
                <>
                  <div
                    className="dct-slider-wrapper"
                    style={styles.sliderWrapper}
                  >
                    <img
                      src={studioResult.compressed_b64}
                      alt="Après Compression"
                      style={styles.sliderImage}
                    />
                    <span
                      style={{
                        ...styles.tagLabel,
                        right: "14px",
                        backgroundColor: "#0645e8",
                      }}
                    >
                      Décodée depuis .ROM
                    </span>
                    <div
                      style={{
                        ...styles.sliderOverlay,
                        clipPath: `inset(0 ${100 - sliderPos}% 0 0)`,
                      }}
                    >
                      <img
                        src={studioResult.original_b64}
                        alt="Originale"
                        style={styles.sliderImage}
                      />
                      <span
                        style={{
                          ...styles.tagLabel,
                          left: "14px",
                          backgroundColor: "rgba(15,23,42,0.85)",
                        }}
                      >
                        Originale ({studioResult.original_kb} KB)
                      </span>
                    </div>
                    <div
                      style={{ ...styles.sliderLine, left: `${sliderPos}%` }}
                    >
                      <div style={styles.sliderHandle}>
                        <MoveHorizontal size={16} color="#fff" />
                      </div>
                    </div>
                    <input
                      type="range"
                      min="0"
                      max="100"
                      value={sliderPos}
                      onChange={(e) => setSliderPos(Number(e.target.value))}
                      style={styles.rangeOverlay}
                    />
                  </div>
                  <div
                    className="dct-studio-metrics"
                    style={styles.studioMetricsGrid}
                  >
                    <div style={styles.studioMetricBox}>
                      <span style={styles.metricTitle}>Réduction du poids</span>
                      <strong style={{ fontSize: "1.4rem", color: "#10b981" }}>
                        -{studioResult.reduction_pct}%
                      </strong>
                      <span style={styles.metricSub}>
                        {studioResult.original_kb} KB →{" "}
                        {studioResult.rom_kb ?? studioResult.compressed_kb} KB
                      </span>
                    </div>
                    <div style={styles.studioMetricBox}>
                      <span style={styles.metricTitle}>
                        Fidélité (PSNR / SSIM)
                      </span>
                      <strong style={{ fontSize: "1.4rem", color: "#38bdf8" }}>
                        {studioResult.metrics.psnr_db} dB
                      </strong>
                      <span style={styles.metricSub}>
                        SSIM : {studioResult.metrics.ssim}
                      </span>
                    </div>
                    <div style={styles.studioMetricBox}>
                      <span style={styles.metricTitle}>
                        Taux de Compression
                      </span>
                      <strong style={{ fontSize: "1.4rem", color: "#a78bfa" }}>
                        {studioResult.metrics.compression_ratio}
                      </strong>
                      <span style={styles.metricSub}>
                        <CheckCircle2
                          size={12}
                          style={{ verticalAlign: "middle" }}
                        />{" "}
                        YCrCb 4:2:0 + RLE
                      </span>
                    </div>
                  </div>
                </>
              ) : studioResult.media_type === "video" ? (
                <div>
                  <div className="dct-lab-grid" style={styles.labMatrixGrid}>
                    <div style={styles.compCard}>
                      <div
                        style={{
                          display: "flex",
                          alignItems: "center",
                          justifyContent: "center",
                          gap: "6px",
                          marginBottom: "6px",
                        }}
                      >
                        <Film size={16} color="#94a3b8" />
                        <h4 style={{ color: "#cbd5e1", margin: 0 }}>
                          Vidéo originale
                        </h4>
                      </div>
                      <span style={styles.sizePill}>
                        {studioResult.original_kb} KB
                      </span>
                      <video
                        src={apiUrl(studioResult.original_video_url)}
                        controls
                        playsInline
                        style={styles.netPreview}
                      />
                    </div>
                    <div style={styles.compCard}>
                      <div
                        style={{
                          display: "flex",
                          alignItems: "center",
                          justifyContent: "center",
                          gap: "6px",
                          marginBottom: "6px",
                        }}
                      >
                        <Volume2 size={16} color="#38bdf8" />
                        <h4 style={{ color: "#38bdf8", margin: 0 }}>
                          Décodée depuis .ROM (DCT + MDCT)
                        </h4>
                      </div>
                      <span style={styles.sizePill}>
                        {studioResult.rom_kb ?? studioResult.compressed_kb} KB
                      </span>
                      <video
                        src={apiUrl(studioResult.compressed_video_url)}
                        controls
                        playsInline
                        style={styles.netPreview}
                      />
                    </div>
                  </div>
                  <div
                    className="dct-studio-metrics"
                    style={styles.studioMetricsGrid}
                  >
                    <div style={styles.studioMetricBox}>
                      <span style={styles.metricTitle}>
                        Réduction vidéo + audio (.ROM)
                      </span>
                      <strong style={{ fontSize: "1.4rem", color: "#10b981" }}>
                        -{studioResult.reduction_pct}%
                      </strong>
                      <span style={styles.metricSub}>
                        {studioResult.original_kb} KB →{" "}
                        {studioResult.rom_kb ?? studioResult.compressed_kb} KB (
                        {studioResult.compression_ratio})
                      </span>
                    </div>
                    <div style={styles.studioMetricBox}>
                      <span style={styles.metricTitle}>
                        Qualité Vidéo (PSNR / SSIM)
                      </span>
                      <strong style={{ fontSize: "1.4rem", color: "#38bdf8" }}>
                        {studioResult.metrics?.psnr_db
                          ? `${studioResult.metrics.psnr_db} dB`
                          : "—"}
                      </strong>
                      <span style={styles.metricSub}>
                        SSIM : {studioResult.metrics?.ssim ?? "—"} (
                        {studioResult.metrics?.frames_count ?? "—"} trames)
                      </span>
                    </div>
                    <div style={styles.studioMetricBox}>
                      <span style={styles.metricTitle}>
                        Qualité Audio MDCT (SNR)
                      </span>
                      <strong style={{ fontSize: "1.4rem", color: "#a78bfa" }}>
                        {studioResult.metrics?.audio_snr_db
                          ? `${studioResult.metrics.audio_snr_db} dB`
                          : "Sans piste audio"}
                      </strong>
                      <span style={styles.metricSub}>
                        <CheckCircle2
                          size={12}
                          style={{ verticalAlign: "middle" }}
                        />{" "}
                        {studioResult.metrics?.codec || "Native ROM v2"}
                      </span>
                    </div>
                  </div>
                </div>
              ) : studioResult.media_type === "audio" ? (
                <div>
                  <div className="dct-lab-grid" style={styles.labMatrixGrid}>
                    <div style={styles.compCard}>
                      <div
                        style={{
                          display: "flex",
                          alignItems: "center",
                          justifyContent: "center",
                          gap: "6px",
                          marginBottom: "6px",
                        }}
                      >
                        <Volume2 size={16} color="#94a3b8" />
                        <h4 style={{ color: "#cbd5e1", margin: 0 }}>
                          Audio original
                        </h4>
                      </div>
                      <span style={styles.sizePill}>
                        {studioResult.original_kb} KB
                      </span>
                      <audio
                        src={apiUrl(studioResult.original_audio_url)}
                        controls
                        style={{ width: "100%", marginTop: "18px" }}
                      />
                    </div>
                    <div style={styles.compCard}>
                      <div
                        style={{
                          display: "flex",
                          alignItems: "center",
                          justifyContent: "center",
                          gap: "6px",
                          marginBottom: "6px",
                        }}
                      >
                        <Activity size={16} color="#38bdf8" />
                        <h4 style={{ color: "#38bdf8", margin: 0 }}>
                          Décodé depuis .ROM (IMDCT)
                        </h4>
                      </div>
                      <span style={styles.sizePill}>
                        {studioResult.rom_kb ?? studioResult.compressed_kb} KB
                      </span>
                      <audio
                        src={apiUrl(studioResult.compressed_audio_url)}
                        controls
                        style={{ width: "100%", marginTop: "18px" }}
                      />
                    </div>
                  </div>
                  <div
                    className="dct-studio-metrics"
                    style={styles.studioMetricsGrid}
                  >
                    <div style={styles.studioMetricBox}>
                      <span style={styles.metricTitle}>
                        Réduction audio (.ROM)
                      </span>
                      <strong style={{ fontSize: "1.4rem", color: "#10b981" }}>
                        -{studioResult.reduction_pct}%
                      </strong>
                      <span style={styles.metricSub}>
                        {studioResult.original_kb} KB →{" "}
                        {studioResult.rom_kb ?? studioResult.compressed_kb} KB
                      </span>
                    </div>
                    <div style={styles.studioMetricBox}>
                      <span style={styles.metricTitle}>
                        Rapport Signal / Bruit (SNR)
                      </span>
                      <strong style={{ fontSize: "1.4rem", color: "#38bdf8" }}>
                        {studioResult.metrics?.audio_snr_db
                          ? `${studioResult.metrics.audio_snr_db} dB`
                          : "—"}
                      </strong>
                      <span style={styles.metricSub}>
                        Fenêtre MDCT 1024 + TDAC
                      </span>
                    </div>
                    <div style={styles.studioMetricBox}>
                      <span style={styles.metricTitle}>
                        Codec &amp; Conteneur
                      </span>
                      <strong style={{ fontSize: "1.1rem", color: "#a78bfa" }}>
                        {studioResult.metrics?.codec || "Native ROM v2 (MDCT)"}
                      </strong>
                      <span style={styles.metricSub}>
                        Taux : {studioResult.compression_ratio} (
                        {studioResult.metrics?.container || ".ROM"})
                      </span>
                    </div>
                  </div>
                </div>
              ) : (
                <div style={styles.emptyViewer}>
                  <Activity size={42} color="#f87171" />
                  <p style={styles.errorText}>
                    Type de média retourné par le serveur non reconnu.
                  </p>
                </div>
              )}
            </div>
          </div>
        </main>
      )}

      {activeTab === "lab" && (
        <main style={styles.container}>
          <div style={{ marginBottom: "28px" }}>
            <h2 className="dct-section-title" style={styles.sectionTitle}>
              Anatomie Technique :{" "}
              <span style={{ color: "#38bdf8" }}>Laboratoire DCT 8×8</span>
            </h2>
            <p style={styles.sectionSub}>
              Visualisez le pipeline mathématique du moteur ROM : centrage des
              pixels, DCT 2D exacte, quantification, parcours Zig-Zag et
              reconstruction IDCT.
            </p>
          </div>

          <div style={styles.card}>
            <div
              style={{
                ...styles.matrixCard,
                marginBottom: "20px",
                borderColor: "rgba(56,189,248,.28)",
              }}
            >
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: "12px",
                  flexWrap: "wrap",
                }}
              >
                <div>
                  <h3
                    style={{
                      margin: "0 0 6px",
                      color: "#e2e8f0",
                      fontSize: "1rem",
                    }}
                  >
                    Analyser votre propre image
                  </h3>
                  <p
                    style={{
                      margin: 0,
                      color: "#94a3b8",
                      fontSize: ".8rem",
                      lineHeight: 1.6,
                    }}
                  >
                    Importez une image : le navigateur extrait une zone réelle
                    de 8×8 pixels en niveaux de gris et calcule DCT,
                    quantification et IDCT localement.
                  </p>
                </div>
                <label
                  style={{
                    ...styles.primaryBtn,
                    cursor: "pointer",
                    padding: "10px 16px",
                  }}
                >
                  <UploadCloud size={17} /> Choisir une image
                  <input
                    type="file"
                    accept="image/*"
                    onChange={(e) => handleLabImageUpload(e.target.files?.[0])}
                    style={{ display: "none" }}
                  />
                </label>
              </div>
              {labImageError && (
                <p style={{ ...styles.errorText, marginBottom: 0 }}>
                  {labImageError}
                </p>
              )}
              {labImageMeta && (
                <div
                  className="dct-lab-upload-grid"
                  style={{
                    display: "grid",
                    gridTemplateColumns:
                      "minmax(160px, 240px) minmax(220px, 1fr)",
                    gap: "18px",
                    alignItems: "center",
                    marginTop: "16px",
                  }}
                >
                  <div>
                    <img
                      src={labImagePreview}
                      alt="Aperçu de l’image analysée"
                      style={{
                        width: "100%",
                        maxHeight: "180px",
                        objectFit: "contain",
                        borderRadius: "10px",
                        background: "#020617",
                        border: "1px solid #334155",
                      }}
                    />
                    <div
                      style={{
                        color: "#94a3b8",
                        fontSize: ".72rem",
                        marginTop: "7px",
                        overflowWrap: "anywhere",
                      }}
                    >
                      {labImageMeta.name}
                    </div>
                    <div style={{ color: "#64748b", fontSize: ".68rem" }}>
                      Image d’analyse : {labImageMeta.width} ×{" "}
                      {labImageMeta.height} px
                    </div>
                  </div>
                  <div>
                    <div
                      style={{
                        display: "flex",
                        justifyContent: "space-between",
                        gap: "8px",
                        color: "#cbd5e1",
                        fontSize: ".8rem",
                      }}
                    >
                      <strong>Position horizontale du bloc</strong>
                      <span>{labBlockX}</span>
                    </div>
                    <input
                      aria-label="Position horizontale du bloc 8 par 8"
                      type="range"
                      min="0"
                      max={Math.max(0, labImageMeta.width - 8)}
                      value={labBlockX}
                      onChange={(e) => setLabBlockX(Number(e.target.value))}
                      style={{
                        width: "100%",
                        accentColor: "#38bdf8",
                        margin: "8px 0 14px",
                      }}
                    />
                    <div
                      style={{
                        display: "flex",
                        justifyContent: "space-between",
                        gap: "8px",
                        color: "#cbd5e1",
                        fontSize: ".8rem",
                      }}
                    >
                      <strong>Position verticale du bloc</strong>
                      <span>{labBlockY}</span>
                    </div>
                    <input
                      aria-label="Position verticale du bloc 8 par 8"
                      type="range"
                      min="0"
                      max={Math.max(0, labImageMeta.height - 8)}
                      value={labBlockY}
                      onChange={(e) => setLabBlockY(Number(e.target.value))}
                      style={{
                        width: "100%",
                        accentColor: "#38bdf8",
                        margin: "8px 0 14px",
                      }}
                    />
                    <div
                      style={{
                        display: "flex",
                        gap: "10px",
                        alignItems: "center",
                        flexWrap: "wrap",
                      }}
                    >
                      <span style={{ color: "#7dd3fc", fontSize: ".78rem" }}>
                        Bloc analysé : x={labBlockX}, y={labBlockY}, 8×8 pixels
                      </span>
                      <button
                        type="button"
                        onClick={clearLabImage}
                        style={styles.secondaryBtn}
                      >
                        Retirer l’image
                      </button>
                    </div>
                  </div>
                </div>
              )}
              {!labImageMeta && (
                <p
                  style={{
                    color: "#64748b",
                    fontSize: ".75rem",
                    margin: "12px 0 0",
                  }}
                >
                  Sans import, vous pouvez continuer avec les trois blocs
                  d’exemple ci-dessous.
                </p>
              )}
            </div>

            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                flexWrap: "wrap",
                gap: "16px",
                marginBottom: "22px",
              }}
            >
              <div style={{ display: "flex", gap: "8px", flexWrap: "wrap" }}>
                {Object.entries(BLOCK_PRESETS).map(([key, preset]) => (
                  <button
                    key={key}
                    onClick={() => {
                      clearLabImage();
                      setSelectedPreset(key);
                    }}
                    style={{
                      ...styles.presetBtn,
                      backgroundColor:
                        selectedPreset === key ? "#0645e8" : "#091020",
                      borderColor:
                        selectedPreset === key ? "#38bdf8" : "#334155",
                      color: selectedPreset === key ? "#fff" : "#94a3b8",
                    }}
                  >
                    <Grid size={14} />
                    <span>{preset.name}</span>
                  </button>
                ))}
              </div>
              <div style={{ minWidth: "230px", flex: "0 1 310px" }}>
                <div
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    marginBottom: "8px",
                  }}
                >
                  <strong style={{ color: "#38bdf8", fontSize: ".9rem" }}>
                    Qualité ROM simulée
                  </strong>
                  <strong style={{ color: "#e2e8f0" }}>{labQuality}%</strong>
                </div>
                <input
                  type="range"
                  min="10"
                  max="100"
                  value={labQuality}
                  onChange={(e) => setLabQuality(Number(e.target.value))}
                  style={{
                    width: "100%",
                    accentColor: "#38bdf8",
                    cursor: "pointer",
                  }}
                />
                <div
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    color: "#64748b",
                    fontSize: ".7rem",
                  }}
                >
                  <span>Compression extrême</span>
                  <span style={{ color: "#38bdf8" }}>
                    {qualityLabel(labQuality)}
                  </span>
                </div>
                <div
                  style={{
                    display: "flex",
                    gap: "6px",
                    marginTop: "8px",
                    flexWrap: "wrap",
                  }}
                >
                  {[25, 50, 75, 90, 100].map((q) => (
                    <button
                      key={q}
                      type="button"
                      onClick={() => setLabQuality(q)}
                      style={{
                        ...styles.presetBtn,
                        padding: "4px 10px",
                        fontSize: ".72rem",
                        backgroundColor:
                          labQuality === q ? "#0645e8" : "#091020",
                        borderColor: labQuality === q ? "#38bdf8" : "#334155",
                        color: labQuality === q ? "#fff" : "#94a3b8",
                      }}
                    >
                      {q === 100 ? "Max" : `${q}%`}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            <div
              style={{
                display: "grid",
                gridTemplateColumns: "repeat(auto-fit, minmax(180px, 1fr))",
                gap: "12px",
                marginBottom: "20px",
              }}
            >
              {[
                [
                  "Pixels modifiés (>2)",
                  `${changedPixels}/64`,
                  "Cellules dont l'écart dépasse 2 niveaux",
                ],
                [
                  "Écart maximal",
                  maxDiff,
                  "Plus grand écart absolu entre original et reconstruit",
                ],
                [
                  "Coefficients nuls",
                  `${zeroCount}/64`,
                  `${Math.round((zeroCount / 64) * 100)}% des coefficients quantifiés sont nuls`,
                ],
                [
                  "Erreur quadratique moyenne",
                  mse.toFixed(2),
                  "MSE entre le bloc original et le bloc reconstruit",
                ],
                [
                  "Qualité PSNR",
                  Number.isFinite(psnr) ? `${psnr.toFixed(2)} dB` : "∞ dB",
                  "Mesure de fidélité après IDCT",
                ],
              ].map(([label, value, note]) => (
                <div
                  key={label}
                  style={{
                    background: "rgba(15,23,42,.72)",
                    border: "1px solid #26364d",
                    borderRadius: "12px",
                    padding: "14px",
                  }}
                >
                  <div style={{ color: "#94a3b8", fontSize: ".76rem" }}>
                    {label}
                  </div>
                  <div
                    style={{
                      color: "#38bdf8",
                      fontSize: "1.45rem",
                      fontWeight: 800,
                      margin: "5px 0",
                    }}
                  >
                    {value}
                  </div>
                  <div
                    style={{
                      color: "#64748b",
                      fontSize: ".7rem",
                      lineHeight: 1.5,
                    }}
                  >
                    {note}
                  </div>
                </div>
              ))}
            </div>

            <div
              style={{
                display: "flex",
                gap: "8px",
                flexWrap: "wrap",
                marginBottom: "16px",
              }}
            >
              {labSteps.map((step, idx) => {
                const active = labActiveStep === idx;
                return (
                  <button
                    key={step.key}
                    type="button"
                    onClick={() => setLabActiveStep(idx)}
                    style={{
                      ...styles.presetBtn,
                      backgroundColor: active ? "#0645e8" : "#091020",
                      borderColor: active ? "#38bdf8" : "#334155",
                      color: active ? "#fff" : "#94a3b8",
                      fontWeight: active ? 700 : 500,
                    }}
                  >
                    {step.title}
                  </button>
                );
              })}
            </div>

            <div
              style={{
                ...styles.formulaBox,
                textAlign: "left",
                marginBottom: "20px",
              }}
            >
              <strong style={{ color: "#e2e8f0" }}>
                {currentLabStep.title}
              </strong>
              <div
                style={{
                  color: "#38bdf8",
                  marginTop: "8px",
                  fontFamily: "ui-monospace, Consolas, monospace",
                  overflowWrap: "anywhere",
                }}
              >
                {currentLabStep.formula}
              </div>
              <p
                style={{
                  color: "#94a3b8",
                  marginBottom: 0,
                  fontSize: ".85rem",
                  lineHeight: 1.7,
                  marginTop: "8px",
                }}
              >
                {currentLabStep.explanation}
              </p>
            </div>

            <div
              style={{
                display: "grid",
                gridTemplateColumns: "repeat(auto-fit, minmax(280px, 1fr))",
                gap: "18px",
              }}
            >
              <div style={styles.matrixCard}>
                <h4 style={styles.matrixHeader}>
                  Étape active : {currentLabStep.title}
                </h4>
                <p
                  style={{ color: "#64748b", fontSize: ".72rem", marginTop: 0 }}
                >
                  {currentLabStep.kind === "centered" &&
                    "Valeurs centrées (f − 128), plage [−128..127]"}
                  {currentLabStep.kind === "dct" &&
                    "Coefficients fréquentiels F(u,v)"}
                  {currentLabStep.kind === "quant" &&
                    "Après division par la table Q (nombreux zéros)"}
                  {currentLabStep.kind === "recon" &&
                    "Pixels reconstruits après IDCT (0..255)"}
                </p>
                <div style={styles.matrixTable}>
                  {currentLabStep.matrix.map((row, r) =>
                    row.map((val, c) => {
                      let bg = "rgba(15,23,42,.95)";
                      let color = "#cbd5e1";
                      if (currentLabStep.kind === "centered") {
                        const intensity = Math.max(
                          0,
                          Math.min(1, (val + 128) / 255),
                        );
                        bg = `rgba(56,189,248,${0.08 + intensity * 0.55})`;
                        color = "#e2e8f0";
                      } else if (currentLabStep.kind === "dct") {
                        if (r === 0 && c === 0) bg = "rgba(6,69,232,.9)";
                        else if (val < 0)
                          bg = `rgba(244,63,94,${Math.min(0.7, Math.abs(val) / 180)})`;
                        else
                          bg = `rgba(139,92,246,${Math.min(0.8, Math.abs(val) / 180)})`;
                        color = "#fff";
                      } else if (currentLabStep.kind === "quant") {
                        if (val === 0) {
                          bg = "rgba(15,23,42,.95)";
                          color = "#475569";
                        } else if (r === 0 && c === 0) {
                          bg = "rgba(6,69,232,.9)";
                          color = "#fff";
                        } else {
                          bg = "rgba(16,185,129,.42)";
                          color = "#fff";
                        }
                      } else {
                        const intensity = Math.max(0, Math.min(1, val / 255));
                        bg = `rgba(16,185,129,${0.08 + intensity * 0.5})`;
                        color = "#e2e8f0";
                      }
                      return (
                        <div
                          key={`cur-${r}-${c}`}
                          title={`(${r}, ${c}) : ${val}`}
                          style={{
                            ...styles.matrixCell,
                            backgroundColor: bg,
                            color,
                          }}
                        >
                          {val}
                        </div>
                      );
                    }),
                  )}
                </div>
              </div>

              <div style={styles.matrixCard}>
                <h4 style={styles.matrixHeader}>
                  Bloc original &amp; différence
                </h4>
                <p
                  style={{ color: "#64748b", fontSize: ".72rem", marginTop: 0 }}
                >
                  Cellule = valeur originale | en rouge : écart avec la
                  reconstruction
                </p>
                <div style={styles.matrixTable}>
                  {currentBlock.map((row, r) =>
                    row.map((val, c) => {
                      const diff = reconstructedBlock[r][c] - val;
                      const diffAbs = Math.abs(diff);
                      const baseIntensity = Math.max(0, Math.min(1, val / 255));
                      let bg = `rgba(56,189,248,${0.08 + baseIntensity * 0.45})`;
                      if (diffAbs > 2) {
                        const severity = Math.min(1, diffAbs / 30);
                        bg = `rgba(239,68,68,${0.15 + severity * 0.65})`;
                      }
                      return (
                        <div
                          key={`orig-${r}-${c}`}
                          title={`Original (${r},${c}) : ${val} | Reconstruit : ${reconstructedBlock[r][c]} | Écart : ${diff > 0 ? "+" : ""}${diff}`}
                          style={{
                            ...styles.matrixCell,
                            backgroundColor: bg,
                            color: "#e2e8f0",
                            fontSize: ".62rem",
                            flexDirection: "column",
                            gap: 0,
                          }}
                        >
                          <span>{val}</span>
                          <span
                            style={{
                              fontSize: ".55rem",
                              color: diffAbs > 2 ? "#fecaca" : "#94a3b8",
                            }}
                          >
                            {diff > 0 ? `+${diff}` : diff}
                          </span>
                        </div>
                      );
                    }),
                  )}
                </div>
              </div>
            </div>

            <div style={{ ...styles.matrixCard, marginTop: "18px" }}>
              <h4 style={styles.matrixHeader}>
                Profil des pixels (ligne centrale)
              </h4>
              <p style={{ color: "#64748b", fontSize: ".72rem", marginTop: 0 }}>
                Barres bleues : original · barres vertes/rouges : reconstruit
                (rouge si écart &gt; 2)
              </p>
              <div
                style={{
                  display: "flex",
                  alignItems: "flex-end",
                  gap: "6px",
                  height: "180px",
                }}
              >
                {currentBlock[4].map((val, i) => {
                  const rec = reconstructedBlock[4][i];
                  const diff = Math.abs(rec - val);
                  return (
                    <div
                      key={`prof-${i}`}
                      style={{
                        flex: 1,
                        display: "flex",
                        flexDirection: "column",
                        alignItems: "center",
                        gap: "2px",
                      }}
                    >
                      <div
                        style={{
                          display: "flex",
                          gap: "2px",
                          alignItems: "flex-end",
                          height: "120px",
                        }}
                      >
                        <div
                          style={{
                            width: "45%",
                            height: `${(val / 255) * 100}%`,
                            backgroundColor: "rgba(56,189,248,.75)",
                            borderRadius: "3px 3px 0 0",
                          }}
                          title={`Original : ${val}`}
                        />
                        <div
                          style={{
                            width: "45%",
                            height: `${(rec / 255) * 100}%`,
                            backgroundColor:
                              diff > 2
                                ? "rgba(239,68,68,.75)"
                                : "rgba(16,185,129,.75)",
                            borderRadius: "3px 3px 0 0",
                          }}
                          title={`Reconstruit : ${rec} (écart ${rec - val})`}
                        />
                      </div>
                      <span
                        style={{
                          fontSize: ".55rem",
                          color: diff > 2 ? "#f87171" : "#64748b",
                        }}
                      >
                        {rec - val > 0 ? "+" : ""}
                        {rec - val}
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>

            <div style={{ ...styles.matrixCard, marginTop: "18px" }}>
              <h4 style={styles.matrixHeader}>
                05 · Sérialisation Zig-Zag → RLE (64 coefficients)
              </h4>
              <p style={{ color: "#64748b", fontSize: ".72rem", marginTop: 0 }}>
                Les coefficients quantifiés sont lus des basses vers les hautes
                fréquences pour regrouper les zéros avant le codage RLE.
              </p>
              <div
                style={{
                  display: "grid",
                  gridTemplateColumns: "repeat(8, minmax(0, 1fr))",
                  gap: "6px",
                }}
              >
                {zigzagValues.map((value, index) => (
                  <div
                    key={`zig-${index}`}
                    title={`Position Zig-Zag ${index + 1}`}
                    style={{
                      background:
                        value === 0 ? "#111c2e" : "rgba(167,139,250,.2)",
                      border: "1px solid #334155",
                      borderRadius: "6px",
                      textAlign: "center",
                      padding: "8px 2px",
                      color: value === 0 ? "#64748b" : "#e2e8f0",
                      fontSize: ".75rem",
                    }}
                  >
                    {value}
                  </div>
                ))}
              </div>
              <div style={{ marginTop: "14px" }}>
                <strong style={{ color: "#e2e8f0", fontSize: ".85rem" }}>
                  Encodage RLE résultant ({rlePairs.length} paires non nulles)
                </strong>
                <p
                  style={{
                    color: "#94a3b8",
                    fontSize: ".78rem",
                    margin: "6px 0 0",
                    lineHeight: 1.7,
                    fontFamily: "ui-monospace, Consolas, monospace",
                  }}
                >
                  {rlePairs.slice(0, 24).map((p, i) => (
                    <span
                      key={i}
                      style={{
                        display: "inline-block",
                        marginRight: "6px",
                        padding: "2px 6px",
                        borderRadius: "5px",
                        background: "rgba(56,189,248,.12)",
                        color: "#7dd3fc",
                      }}
                    >
                      ({p.run}, {p.value})
                    </span>
                  ))}
                  {rlePairs.length > 24 && (
                    <span style={{ color: "#64748b" }}>
                      … +{rlePairs.length - 24} paires
                    </span>
                  )}
                </p>
              </div>
            </div>
          </div>
        </main>
      )}

      {activeTab === "how" && (
        <main style={styles.container}>
          <div style={{ marginBottom: "28px" }}>
            <h2 className="dct-section-title" style={styles.sectionTitle}>
              Comment ça marche :{" "}
              <span style={{ color: "#38bdf8" }}>Le Voyage des Données</span>
            </h2>
            <p style={styles.sectionSub}>
              Cliquez sur chaque étape pour inspecter le traitement natif
              appliqué par le moteur .ROM v2 aux images, vidéos et flux audio.
            </p>
          </div>
          <div className="dct-steps-grid" style={styles.stepsGrid}>
            {workflowSteps.map((step, index) => {
              const Icon = step.icon;
              const isSelected = activeWorkStep === index;
              return (
                <div
                  key={step.num}
                  onClick={() => setActiveWorkStep(index)}
                  style={{
                    ...styles.stepCard,
                    borderColor: isSelected
                      ? "#38bdf8"
                      : "rgba(255, 255, 255, 0.08)",
                    boxShadow: isSelected
                      ? "0 0 25px rgba(56, 189, 248, 0.25)"
                      : "none",
                    transform: isSelected ? "translateY(-4px)" : "none",
                  }}
                >
                  <div style={styles.stepTop}>
                    <span style={styles.stepNum}>{step.num}</span>
                    <div style={styles.featureIconBox}>
                      <Icon size={20} color="#38bdf8" />
                    </div>
                  </div>
                  <span
                    style={{
                      fontSize: "0.75rem",
                      color: "#38bdf8",
                      fontWeight: "bold",
                    }}
                  >
                    {step.subtitle}
                  </span>
                  <h3 style={{ ...styles.featureTitle, marginTop: "4px" }}>
                    {step.title}
                  </h3>
                  <p style={styles.featureText}>{step.desc}</p>
                </div>
              );
            })}
          </div>
          <div
            style={{
              ...styles.card,
              marginTop: "24px",
              borderColor: "rgba(56, 189, 248, 0.3)",
            }}
          >
            <div style={{ display: "flex", alignItems: "center", gap: "12px" }}>
              <Activity size={22} color="#38bdf8" />
              <div>
                <strong style={{ color: "#f8fafc", fontSize: "1.05rem" }}>
                  Détail technique — Étape {workflowSteps[activeWorkStep].num} :{" "}
                  {workflowSteps[activeWorkStep].title}
                </strong>
                <p
                  style={{
                    margin: "4px 0 0 0",
                    color: "#94a3b8",
                    fontSize: "0.92rem",
                  }}
                >
                  {workflowSteps[activeWorkStep].details}
                </p>
              </div>
            </div>
          </div>
        </main>
      )}

      {activeTab === "benchmark" && (
        <main style={styles.container}>
          <div style={{ marginBottom: "28px" }}>
            <h2 className="dct-section-title" style={styles.sectionTitle}>
              Preuve Expérimentale :{" "}
              <span style={{ color: "#38bdf8" }}>ROM v2 vs Standards</span>
            </h2>
            <p style={styles.sectionSub}>
              Validation objective par PSNR, SSIM et SNR démontrant la
              conservation de la qualité avec une compression supérieure.
            </p>
          </div>
          <div style={{ ...styles.card, marginBottom: "24px" }}>
            <h3 style={styles.panelTitle}>
              Graphiques Comparatifs de Performance
            </h3>
            <div
              style={{ display: "flex", flexDirection: "column", gap: "22px" }}
            >
              {benchmarkMetrics.map((m, i) => (
                <div
                  key={i}
                  style={{
                    backgroundColor: "#091020",
                    padding: "16px",
                    borderRadius: "12px",
                  }}
                >
                  <strong
                    style={{
                      display: "block",
                      marginBottom: "12px",
                      color: "#e2e8f0",
                    }}
                  >
                    {m.label}
                  </strong>
                  <div className="dct-bar-row" style={styles.barRow}>
                    <span style={styles.barLabel}>DCT LINK (.ROM v2)</span>
                    <div style={styles.barTrack}>
                      <div
                        style={{
                          ...styles.barFill,
                          width: `${m.romPct}%`,
                          backgroundColor: "#0645e8",
                        }}
                      />
                    </div>
                    <span style={{ ...styles.barValue, color: "#38bdf8" }}>
                      {m.romText}
                    </span>
                  </div>
                  <div className="dct-bar-row" style={styles.barRow}>
                    <span style={styles.barLabel}>JPEG / Standard</span>
                    <div style={styles.barTrack}>
                      <div
                        style={{
                          ...styles.barFill,
                          width: `${m.jpgPct}%`,
                          backgroundColor: "#64748b",
                        }}
                      />
                    </div>
                    <span style={styles.barValue}>{m.jpgText}</span>
                  </div>
                  <div className="dct-bar-row" style={styles.barRow}>
                    <span style={styles.barLabel}>Brut (PNG / WAV)</span>
                    <div style={styles.barTrack}>
                      <div
                        style={{
                          ...styles.barFill,
                          width: `${m.pngPct}%`,
                          backgroundColor: "#334155",
                        }}
                      />
                    </div>
                    <span style={styles.barValue}>{m.pngText}</span>
                  </div>
                </div>
              ))}
            </div>
          </div>
          <div style={styles.card}>
            <table className="dct-table" style={styles.table}>
              <thead>
                <tr>
                  <th style={styles.th}>Critère d&apos;Évaluation</th>
                  <th style={styles.th}>ROM v1 (Ancien) / JPEG</th>
                  <th style={{ ...styles.th, color: "#38bdf8" }}>
                    DCT LINK (.ROM v2 Natif)
                  </th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td style={styles.td}>
                    <strong>Pipeline Images</strong>
                  </td>
                  <td style={styles.td}>YCrCb 4:4:4 sans RLE</td>
                  <td
                    style={{
                      ...styles.td,
                      color: "#10b981",
                      fontWeight: "bold",
                    }}
                  >
                    YCrCb 4:2:0 + Tables Y/C + Zig-Zag + RLE
                  </td>
                </tr>
                <tr>
                  <td style={styles.td}>
                    <strong>Pipeline Vidéo</strong>
                  </td>
                  <td style={styles.td}>Dépendance externe H.264</td>
                  <td
                    style={{
                      ...styles.td,
                      color: "#38bdf8",
                      fontWeight: "bold",
                    }}
                  >
                    Natif : I-Frames + Delta P-Frames + DCT 8×8
                  </td>
                </tr>
                <tr>
                  <td style={styles.td}>
                    <strong>Pipeline Audio</strong>
                  </td>
                  <td style={styles.td}>Dépendance externe AAC</td>
                  <td
                    style={{
                      ...styles.td,
                      color: "#10b981",
                      fontWeight: "bold",
                    }}
                  >
                    Natif : MDCT (N=1024) + Sine Window + TDAC
                  </td>
                </tr>
                <tr>
                  <td style={styles.td}>
                    <strong>Validation de Qualité</strong>
                  </td>
                  <td style={styles.td}>Taille seule</td>
                  <td
                    style={{
                      ...styles.td,
                      color: "#a78bfa",
                      fontWeight: "bold",
                    }}
                  >
                    PSNR (dB) + SSIM + Audio SNR (dB)
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </main>
      )}

      {activeTab === "docs" && (
        <main style={styles.container}>
          <div style={{ marginBottom: "28px" }}>
            <h2 className="dct-section-title" style={styles.sectionTitle}>
              Architecture &amp; Documentation :{" "}
              <span style={{ color: "#38bdf8" }}>Conteneur .ROM v2</span>
            </h2>
            <p style={styles.sectionSub}>
              Structure technique de la plateforme DCT LINK, architecture
              logicielle et spécification binaire du format .ROM v2 (28 octets).
            </p>
          </div>
          <div className="dct-features-grid" style={styles.featuresGrid}>
            <div style={styles.featureCard}>
              <div style={styles.featureIconBox}>
                <Code2 size={22} color="#38bdf8" />
              </div>
              <h3 style={styles.featureTitle}>Couche Frontend (UI/UX)</h3>
              <p style={styles.featureText}>
                Développée avec <strong>React 18 + Vite + Lucide Icons</strong>,
                interface Glassmorphism, comparateur temps réel Avant/Après,
                lecteurs vidéo/audio et laboratoire DCT interactif.
              </p>
            </div>
            <div style={styles.featureCard}>
              <div style={styles.featureIconBox}>
                <Server size={22} color="#38bdf8" />
              </div>
              <h3 style={styles.featureTitle}>Moteur Natif (dct_engine.py)</h3>
              <p style={styles.featureText}>
                Implémentation pure <strong>NumPy + OpenCV + Python</strong> de
                la DCT 2D, IDCT, prédiction inter-trames (Delta), MDCT/IMDCT
                audio, RLE et calcul PSNR/SSIM/SNR.
              </p>
            </div>
            <div style={styles.featureCard}>
              <div style={styles.featureIconBox}>
                <Box size={22} color="#38bdf8" />
              </div>
              <h3 style={styles.featureTitle}>
                Structure Binaire (Header ROM2)
              </h3>
              <p style={styles.featureText}>
                En-tête évolutif de 28 octets (
                <code>
                  Magic &quot;ROM2&quot; + Version + Type + Géométrie + MDCT
                </code>
                ) suivi du flux Zig-Zag + RLE compressé par{" "}
                <strong>zlib</strong>.
              </p>
            </div>
          </div>
          <div style={{ ...styles.card, marginTop: "24px" }}>
            <div
              style={{
                display: "flex",
                alignItems: "center",
                gap: "8px",
                marginBottom: "14px",
              }}
            >
              <Terminal size={20} color="#38bdf8" />
              <h3 style={{ margin: 0, fontSize: "1.1rem" }}>
                Architecture des Endpoints API &amp; En-tête ROM2
              </h3>
            </div>
            <table className="dct-table" style={styles.table}>
              <thead>
                <tr>
                  <th style={styles.th}>Endpoint / Champ</th>
                  <th style={styles.th}>Protocole / Taille</th>
                  <th style={styles.th}>Rôle Technique</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td style={styles.td}>
                    <code>/api/studio-compress</code>
                  </td>
                  <td style={styles.td}>POST (HTTP)</td>
                  <td style={styles.td}>
                    Encodage et décodage natif .ROM v2 pour images (DCT), vidéos
                    (DCT+Delta+MDCT) et audio (MDCT)
                  </td>
                </tr>
                <tr>
                  <td style={styles.td}>
                    <code>/api/download-rom/&lt;file&gt;</code>
                  </td>
                  <td style={styles.td}>GET (HTTP)</td>
                  <td style={styles.td}>
                    Exportation directe du fichier binaire authentique{" "}
                    <code>.rom</code>
                  </td>
                </tr>
                <tr>
                  <td style={styles.td}>
                    <code>Header ROM2</code>
                  </td>
                  <td style={styles.td}>28 Bytes (Big-Endian)</td>
                  <td style={styles.td}>
                    <code>ROM2 (4B)</code> · Version (1B) · Type (1B) · Flags
                    (1B) · Qualité (1B) · W×H (4B) · Frames/FPS (6B) · Audio
                    MDCT (6B) · PayloadLen (4B)
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </main>
      )}

      <footer className="dct-footer" style={styles.footer}>
        <div style={styles.footerBrand}>
          <span style={styles.footerMark}>DCT</span>
          <div>
            <strong style={{ color: "#e2e8f0", letterSpacing: ".04em" }}>
              DCT LINK
            </strong>
            <span
              style={{ display: "block", color: "#64748b", fontSize: ".75rem" }}
            >
              Smart Compression &amp; Transmission
            </span>
          </div>
        </div>
        <div style={styles.footerCenter}>
          Projet académique · Université Dr Moulay Tahar de Saïda
        </div>
        <div style={styles.footerRight}>
          © {new Date().getFullYear()}{" "}
          <span style={{ color: "#38bdf8" }}>DCT LINK</span>
        </div>
      </footer>
    </div>
  );
}

const styles = {
  page: {
    width: "100%",
    minWidth: 0,
    minHeight: "100vh",
    backgroundColor: "#060b19",
    backgroundImage:
      "radial-gradient(circle at 15% 20%, rgba(6, 69, 232, 0.18), transparent 40%), radial-gradient(circle at 85% 75%, rgba(56, 189, 248, 0.12), transparent 40%)",
    color: "#f8fafc",
    fontFamily: "system-ui, -apple-system, 'Segoe UI', sans-serif",
  },
  navbar: {
    display: "flex",
    flexDirection: "column",
    gap: "0",
    width: "100%",
    boxSizing: "border-box",
    padding: "10px clamp(18px, 3vw, 48px) 0",
    borderBottom: "1px solid rgba(255, 255, 255, 0.08)",
    backgroundColor: "rgba(6, 11, 25, 0.91)",
    backdropFilter: "blur(16px)",
    position: "sticky",
    top: 0,
    zIndex: 50,
  },
  navTopRow: {
    display: "flex",
    justifyContent: "space-between",
    alignItems: "center",
    gap: "16px",
    minHeight: "58px",
    paddingBottom: "8px",
  },
  brand: {
    display: "flex",
    alignItems: "center",
    gap: "12px",
    cursor: "pointer",
    flexShrink: 0,
  },
  universityLogo: {
    display: "block",
    width: "clamp(92px, 10vw, 142px)",
    height: "48px",
    objectFit: "contain",
    mixBlendMode: "screen",
    filter: "brightness(1.2) saturate(1.08)",
    opacity: 0.96,
  },
  brandDivider: {
    width: "1px",
    height: "36px",
    background: "rgba(148, 163, 184, 0.28)",
    margin: "0 2px",
  },
  logoIcon: {
    background: "linear-gradient(135deg, #0645e8, #38bdf8)",
    padding: "8px 12px",
    borderRadius: "10px",
    fontWeight: "900",
    fontSize: "0.95rem",
    letterSpacing: "1px",
  },
  brandTitle: { display: "block", fontWeight: "bold", fontSize: "1.1rem" },
  brandSub: { display: "block", fontSize: "0.75rem", color: "#38bdf8" },
  navLinks: {
    display: "flex",
    alignItems: "stretch",
    justifyContent: "center",
    gap: "clamp(4px, 1.4vw, 22px)",
    width: "100%",
    overflowX: "auto",
    scrollbarWidth: "none",
    borderTop: "1px solid rgba(148, 163, 184, 0.10)",
  },
  navBtn: {
    position: "relative",
    display: "inline-flex",
    alignItems: "center",
    justifyContent: "center",
    gap: "9px",
    padding: "15px clamp(8px, 1.3vw, 18px) 13px",
    border: "none",
    borderRadius: "9px 9px 0 0",
    whiteSpace: "nowrap",
    fontSize: "0.84rem",
    fontWeight: "600",
    cursor: "pointer",
    transition: "all 0.22s ease",
  },
  navNumber: {
    fontSize: "0.67rem",
    fontWeight: "800",
    letterSpacing: "0.04em",
  },
  ctaSmall: {
    display: "inline-flex",
    alignItems: "center",
    gap: "9px",
    background: "linear-gradient(110deg, #0645e8, #0284c7)",
    color: "#fff",
    border: "1px solid rgba(125, 211, 252, .35)",
    padding: "10px 16px",
    borderRadius: "10px",
    fontWeight: "700",
    fontSize: "0.84rem",
    cursor: "pointer",
    whiteSpace: "nowrap",
    boxShadow: "0 7px 24px rgba(2, 132, 199, .18)",
  },
  container: {
    width: "100%",
    maxWidth: "none",
    boxSizing: "border-box",
    margin: 0,
    padding: "clamp(20px, 3.2vw, 52px) clamp(14px, 4vw, 64px)",
  },
  sectionTitle: { fontSize: "1.85rem", margin: "0 0 8px 0", color: "#f8fafc" },
  sectionSub: { margin: 0, color: "#94a3b8", fontSize: "1rem" },
  heroGrid: {
    display: "grid",
    gridTemplateColumns: "1.05fr 0.95fr",
    gap: "40px",
    alignItems: "center",
    marginBottom: "52px",
  },
  heroContent: { display: "flex", flexDirection: "column", gap: "20px" },
  pillBadge: {
    display: "inline-flex",
    alignItems: "center",
    gap: "8px",
    backgroundColor: "rgba(6, 69, 232, 0.18)",
    border: "1px solid rgba(56, 189, 248, 0.3)",
    padding: "6px 14px",
    borderRadius: "999px",
    fontSize: "0.82rem",
    color: "#e2e8f0",
    width: "fit-content",
  },
  heroTitle: {
    fontSize: "2.6rem",
    lineHeight: "1.2",
    margin: 0,
    fontWeight: "800",
  },
  gradientText: {
    background: "linear-gradient(90deg, #38bdf8, #60a5fa)",
    WebkitBackgroundClip: "text",
    WebkitTextFillColor: "transparent",
  },
  heroDesc: {
    fontSize: "1.05rem",
    lineHeight: "1.7",
    color: "#94a3b8",
    margin: 0,
  },
  heroButtons: {
    display: "flex",
    gap: "14px",
    marginTop: "6px",
    flexWrap: "wrap",
  },
  primaryBtn: {
    display: "inline-flex",
    alignItems: "center",
    gap: "8px",
    backgroundColor: "#0645e8",
    color: "#fff",
    border: "none",
    padding: "14px 24px",
    borderRadius: "999px",
    fontWeight: "bold",
    fontSize: "0.92rem",
    cursor: "pointer",
    boxShadow: "0 8px 25px rgba(6, 69, 232, 0.45)",
  },
  secondaryBtn: {
    display: "inline-flex",
    alignItems: "center",
    gap: "8px",
    backgroundColor: "rgba(255, 255, 255, 0.04)",
    color: "#e2e8f0",
    border: "1px solid rgba(255, 255, 255, 0.15)",
    padding: "14px 22px",
    borderRadius: "999px",
    fontWeight: "600",
    fontSize: "0.92rem",
    cursor: "pointer",
  },
  authorsBox: {
    marginTop: "8px",
    paddingTop: "16px",
    borderTop: "1px solid rgba(255, 255, 255, 0.08)",
    fontSize: "0.85rem",
    color: "#64748b",
  },
  videoFrameWrapper: {
    backgroundColor: "#0c1428",
    borderRadius: "20px",
    border: "1px solid rgba(56, 189, 248, 0.25)",
    boxShadow: "0 20px 50px rgba(0, 0, 0, 0.6), 0 0 30px rgba(6, 69, 232, 0.2)",
    overflow: "hidden",
  },
  videoHeader: {
    display: "flex",
    justifyContent: "space-between",
    alignItems: "center",
    padding: "12px 18px",
    backgroundColor: "#091020",
    borderBottom: "1px solid rgba(255, 255, 255, 0.06)",
  },
  dots: { display: "flex", gap: "6px" },
  dot: { width: "10px", height: "10px", borderRadius: "50%" },
  videoBadge: { fontSize: "0.75rem", color: "#38bdf8", fontWeight: "bold" },
  videoContainer: {
    position: "relative",
    aspectRatio: "16 / 10",
    backgroundColor: "#030712",
  },
  videoPlayer: {
    width: "100%",
    height: "100%",
    objectFit: "cover",
    display: "block",
  },
  videoFallback: {
    height: "100%",
    display: "flex",
    flexDirection: "column",
    alignItems: "center",
    justifyContent: "center",
    padding: "24px",
  },
  videoOverlay: {
    position: "absolute",
    bottom: 0,
    left: 0,
    right: 0,
    padding: "18px",
    background: "linear-gradient(to top, rgba(6, 11, 25, 0.95), transparent)",
  },
  featuresGrid: {
    display: "grid",
    gridTemplateColumns: "repeat(3, 1fr)",
    gap: "20px",
  },
  pipelineSection: {
    padding: "clamp(20px, 3vw, 34px)",
    borderRadius: "22px",
    border: "1px solid rgba(56,189,248,.16)",
    background: "linear-gradient(145deg, rgba(9,16,32,.88), rgba(8,18,38,.72))",
  },
  pipelineHeading: {
    display: "flex",
    justifyContent: "space-between",
    alignItems: "end",
    gap: "20px",
    marginBottom: "24px",
    flexWrap: "wrap",
  },
  sectionEyebrow: {
    color: "#38bdf8",
    fontSize: ".7rem",
    fontWeight: "800",
    letterSpacing: ".16em",
  },
  textLinkBtn: {
    display: "inline-flex",
    alignItems: "center",
    gap: "8px",
    padding: "10px 0",
    border: "none",
    background: "transparent",
    color: "#7dd3fc",
    fontWeight: "700",
    cursor: "pointer",
  },
  pipelineGrid: {
    display: "grid",
    gridTemplateColumns: "repeat(4, minmax(0, 1fr))",
    gap: "14px",
  },
  pipelineCard: {
    minWidth: 0,
    minHeight: "190px",
    display: "flex",
    flexDirection: "column",
    alignItems: "flex-start",
    textAlign: "left",
    gap: "10px",
    padding: "18px",
    border: "1px solid",
    borderRadius: "16px",
    color: "#f8fafc",
    cursor: "pointer",
    transition: "all .25s ease",
  },
  pipelineCardTop: {
    display: "flex",
    width: "100%",
    alignItems: "center",
    justifyContent: "space-between",
    marginBottom: "4px",
  },
  pipelineNumber: {
    fontSize: "1.3rem",
    fontWeight: "900",
    color: "rgba(125,211,252,.55)",
  },
  pipelineIcon: {
    width: "38px",
    height: "38px",
    display: "grid",
    placeItems: "center",
    borderRadius: "11px",
    background: "rgba(56,189,248,.1)",
  },
  pipelineTitle: { fontSize: ".96rem", lineHeight: 1.35 },
  pipelineSubtitle: { color: "#94a3b8", fontSize: ".78rem", lineHeight: 1.5 },
  pipelineSelect: { fontSize: ".72rem", fontWeight: "700", marginTop: "auto" },
  pipelineDetail: {
    display: "flex",
    gap: "14px",
    alignItems: "flex-start",
    padding: "18px",
    marginTop: "16px",
    borderRadius: "14px",
    background: "rgba(2,132,199,.08)",
    border: "1px solid rgba(56,189,248,.16)",
  },
  pipelinePulse: {
    flex: "0 0 9px",
    width: "9px",
    height: "9px",
    marginTop: "6px",
    borderRadius: "50%",
    background: "#38bdf8",
    boxShadow: "0 0 16px #38bdf8",
  },
  quickActions: {
    display: "flex",
    justifyContent: "space-between",
    alignItems: "center",
    gap: "24px",
    flexWrap: "wrap",
    marginTop: "26px",
    padding: "24px 4px",
  },
  quickActionButtons: { display: "flex", flexWrap: "wrap", gap: "12px" },
  footer: {
    display: "flex",
    alignItems: "center",
    justifyContent: "space-between",
    gap: "18px",
    flexWrap: "wrap",
    padding: "22px clamp(18px, 4vw, 64px)",
    borderTop: "1px solid rgba(148,163,184,.12)",
    background: "rgba(4,9,20,.72)",
  },
  footerBrand: { display: "flex", alignItems: "center", gap: "10px" },
  footerMark: {
    padding: "8px 10px",
    borderRadius: "9px",
    color: "white",
    fontWeight: "900",
    background: "linear-gradient(135deg,#0645e8,#38bdf8)",
  },
  footerCenter: { color: "#64748b", fontSize: ".78rem" },
  footerRight: { color: "#64748b", fontSize: ".78rem" },
  featureCard: {
    backgroundColor: "rgba(15, 23, 42, 0.65)",
    border: "1px solid rgba(255, 255, 255, 0.08)",
    borderRadius: "16px",
    padding: "24px",
  },
  featureIconBox: {
    width: "44px",
    height: "44px",
    borderRadius: "12px",
    backgroundColor: "rgba(6, 69, 232, 0.2)",
    display: "flex",
    alignItems: "center",
    justifyContent: "center",
    marginBottom: "14px",
  },
  featureTitle: { margin: "0 0 8px 0", fontSize: "1.08rem", color: "#f1f5f9" },
  featureText: {
    margin: 0,
    fontSize: "0.9rem",
    lineHeight: "1.6",
    color: "#94a3b8",
  },
  card: {
    backgroundColor: "rgba(15, 23, 42, 0.75)",
    border: "1px solid rgba(255, 255, 255, 0.08)",
    borderRadius: "18px",
    padding: "24px",
  },
  studioGrid: {
    display: "grid",
    gridTemplateColumns: "330px 1fr",
    gap: "24px",
    alignItems: "start",
  },
  panelTitle: { margin: "0 0 16px 0", fontSize: "1.1rem", color: "#e2e8f0" },
  uploadZone: {
    display: "flex",
    flexDirection: "column",
    alignItems: "center",
    justifyContent: "center",
    padding: "24px 16px",
    borderRadius: "14px",
    border: "1.5px dashed rgba(56, 189, 248, 0.45)",
    backgroundColor: "rgba(6, 11, 25, 0.6)",
    cursor: "pointer",
    textAlign: "center",
    gap: "4px",
  },
  errorText: { color: "#f87171", fontSize: "0.85rem", marginTop: "12px" },
  downloadBtn: {
    display: "flex",
    alignItems: "center",
    justifyContent: "center",
    gap: "8px",
    marginTop: "14px",
    padding: "12px",
    borderRadius: "999px",
    backgroundColor: "rgba(16, 185, 129, 0.15)",
    border: "1px solid #10b981",
    color: "#34d399",
    textDecoration: "none",
    fontWeight: "bold",
    fontSize: "0.88rem",
  },
  emptyViewer: {
    height: "360px",
    display: "flex",
    flexDirection: "column",
    alignItems: "center",
    justifyContent: "center",
    gap: "12px",
  },
  sliderWrapper: {
    position: "relative",
    width: "100%",
    height: "380px",
    borderRadius: "14px",
    overflow: "hidden",
    backgroundColor: "#030712",
    border: "1px solid rgba(56, 189, 248, 0.25)",
    userSelect: "none",
  },
  sliderOverlay: { position: "absolute", inset: 0, overflow: "hidden" },
  sliderImage: {
    width: "100%",
    height: "100%",
    objectFit: "contain",
    display: "block",
  },
  tagLabel: {
    position: "absolute",
    top: "14px",
    padding: "5px 12px",
    borderRadius: "999px",
    fontSize: "0.78rem",
    fontWeight: "bold",
    color: "#fff",
    zIndex: 5,
  },
  sliderLine: {
    position: "absolute",
    top: 0,
    bottom: 0,
    width: "3px",
    backgroundColor: "#38bdf8",
    transform: "translateX(-50%)",
    zIndex: 10,
    pointerEvents: "none",
  },
  sliderHandle: {
    position: "absolute",
    top: "50%",
    left: "50%",
    transform: "translate(-50%, -50%)",
    width: "36px",
    height: "36px",
    borderRadius: "50%",
    backgroundColor: "#0645e8",
    border: "2px solid #38bdf8",
    display: "flex",
    alignItems: "center",
    justifyContent: "center",
  },
  rangeOverlay: {
    position: "absolute",
    inset: 0,
    width: "100%",
    height: "100%",
    opacity: 0,
    cursor: "ew-resize",
    zIndex: 20,
    margin: 0,
  },
  studioMetricsGrid: {
    display: "grid",
    gridTemplateColumns: "repeat(3, 1fr)",
    gap: "16px",
    marginTop: "20px",
  },
  studioMetricBox: {
    backgroundColor: "#091020",
    border: "1px solid rgba(255, 255, 255, 0.06)",
    borderRadius: "12px",
    padding: "16px",
    display: "flex",
    flexDirection: "column",
    gap: "4px",
  },
  metricTitle: { fontSize: "0.8rem", color: "#94a3b8" },
  metricSub: { fontSize: "0.78rem", color: "#64748b" },
  labMatrixGrid: {
    display: "grid",
    gridTemplateColumns: "1fr 1fr",
    gap: "24px",
  },
  presetBtn: {
    display: "inline-flex",
    alignItems: "center",
    gap: "6px",
    padding: "8px 14px",
    borderRadius: "999px",
    border: "1px solid #334155",
    fontSize: "0.82rem",
    cursor: "pointer",
  },
  matrixCard: {
    backgroundColor: "#091020",
    padding: "18px",
    borderRadius: "14px",
    border: "1px solid rgba(255, 255, 255, 0.06)",
  },
  matrixHeader: { margin: "0 0 14px 0", color: "#e2e8f0", fontSize: "0.95rem" },
  matrixTable: {
    display: "grid",
    gridTemplateColumns: "repeat(8, 1fr)",
    gap: "4px",
  },
  matrixCell: {
    aspectRatio: "1 / 1",
    display: "flex",
    alignItems: "center",
    justifyContent: "center",
    fontSize: "0.75rem",
    borderRadius: "6px",
    border: "1px solid rgba(255, 255, 255, 0.05)",
  },
  formulaBox: {
    marginTop: "20px",
    padding: "14px 18px",
    backgroundColor: "rgba(6, 69, 232, 0.15)",
    border: "1px solid rgba(56, 189, 248, 0.3)",
    borderRadius: "12px",
    fontSize: "0.9rem",
    textAlign: "center",
  },
  stepsGrid: {
    display: "grid",
    gridTemplateColumns: "repeat(4, 1fr)",
    gap: "20px",
  },
  stepCard: {
    backgroundColor: "rgba(15, 23, 42, 0.75)",
    border: "1px solid rgba(255, 255, 255, 0.08)",
    borderRadius: "16px",
    padding: "22px",
    cursor: "pointer",
    transition: "all 0.2s",
  },
  stepTop: {
    display: "flex",
    justifyContent: "space-between",
    alignItems: "center",
    marginBottom: "12px",
  },
  stepNum: {
    fontSize: "1.6rem",
    fontWeight: "900",
    color: "rgba(56, 189, 248, 0.4)",
  },
  barRow: {
    display: "grid",
    gridTemplateColumns: "150px 1fr 230px",
    alignItems: "center",
    gap: "12px",
    marginBottom: "8px",
  },
  barLabel: { fontSize: "0.85rem", color: "#cbd5e1" },
  barTrack: {
    height: "10px",
    backgroundColor: "#1e293b",
    borderRadius: "999px",
    overflow: "hidden",
  },
  barFill: {
    height: "100%",
    borderRadius: "999px",
    transition: "width 0.4s ease",
  },
  barValue: { fontSize: "0.82rem", color: "#94a3b8", textAlign: "right" },
  table: { width: "100%", borderCollapse: "collapse", textAlign: "left" },
  th: {
    padding: "14px 16px",
    borderBottom: "1px solid rgba(255, 255, 255, 0.1)",
    color: "#94a3b8",
    fontSize: "0.9rem",
  },
  td: {
    padding: "16px",
    borderBottom: "1px solid rgba(255, 255, 255, 0.05)",
    fontSize: "0.95rem",
    color: "#e2e8f0",
  },
  compCard: {
    backgroundColor: "#091020",
    padding: "14px",
    borderRadius: "12px",
    border: "1px solid rgba(255, 255, 255, 0.06)",
    textAlign: "center",
  },
  sizePill: {
    display: "inline-block",
    backgroundColor: "#1e293b",
    padding: "3px 10px",
    borderRadius: "999px",
    fontSize: "0.8rem",
    marginBottom: "10px",
  },
  netPreview: {
    width: "100%",
    maxHeight: "220px",
    objectFit: "contain",
    borderRadius: "8px",
    backgroundColor: "#000",
  },
};
