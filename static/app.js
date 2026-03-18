const { useEffect, useMemo, useRef, useState } = React;

function formatPercent(value) {
  return `${(value * 100).toFixed(2)}%`;
}

function getAverageConfidence(result) {
  if (!result) return 0;

  const primary = Array.isArray(result.ocr_texts) && result.ocr_texts.length
    ? result.ocr_texts
    : Array.isArray(result.detections)
      ? result.detections
      : [];

  if (!primary.length) return 0;

  const total = primary.reduce((sum, item) => sum + (Number(item.confidence) || 0), 0);
  return total / primary.length;
}

function getUsageLabel(plateType) {
  if (!plateType || plateType === "ไม่ระบุ") return "ไม่ระบุ";
  if (plateType.includes("แดง")) return "ชั่วคราว";
  if (plateType.includes("เหลือง")) return "รถรับจ้าง";
  if (plateType.includes("ขาว")) return "ส่วนบุคคล";
  return plateType.replace(/^ป้าย/u, "").trim() || "ไม่ระบุ";
}

function getPlateAppearance(plateType) {
  if (!plateType || plateType === "ไม่ระบุ") return "ไม่ระบุ";
  if (plateType.includes("แดง")) return "แดง (ชั่วคราว)";
  if (plateType.includes("เหลือง")) return "เหลือง (รถรับจ้าง)";
  if (plateType.includes("ขาว")) return "ขาว (ส่วนบุคคล)";
  return plateType.replace(/^ป้าย/u, "").trim() || "ไม่ระบุ";
}

function getVehicleLabel(vehicleType, usageLabel) {
  if (!vehicleType || vehicleType === "ไม่ระบุ") return "ไม่ระบุ";

  const base = vehicleType.includes("มอเตอร์ไซค์")
    ? "รถจักรยานยนต์"
    : vehicleType;

  if (!usageLabel || usageLabel === "ไม่ระบุ") {
    return base;
  }

  return `${base}${usageLabel}`;
}

function App() {
  const bootstrapEl = document.getElementById("bootstrap-data");
  const bootstrap = bootstrapEl ? JSON.parse(bootstrapEl.textContent) : {};

  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [dragging, setDragging] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const fileInputRef = useRef(null);

  const modelState = useMemo(
    () => (bootstrap.model_ready ? "พร้อมใช้งาน" : "ยังไม่พร้อม"),
    [bootstrap.model_ready]
  );

  const ocrState = useMemo(
    () => (bootstrap.ocr_ready ? "พร้อมใช้งาน" : "ยังไม่พร้อม"),
    [bootstrap.ocr_ready]
  );

  const modalImage = useMemo(() => {
    if (!result) return "";
    if (preview) return preview;
    if (result.annotated_image) return `data:image/jpeg;base64,${result.annotated_image}`;
    return "";
  }, [preview, result]);

  const usageLabel = useMemo(() => getUsageLabel(result?.plate_type), [result]);
  const plateAppearance = useMemo(() => getPlateAppearance(result?.plate_type), [result]);
  const vehicleLabel = useMemo(
    () => getVehicleLabel(result?.vehicle_type, usageLabel),
    [result, usageLabel]
  );
  const averageConfidence = useMemo(() => getAverageConfidence(result), [result]);

  useEffect(() => {
    if (!result) return undefined;

    const onKeyDown = (event) => {
      if (event.key === "Escape") {
        setResult(null);
      }
    };

    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [result]);

  const resetAll = () => {
    setFile(null);
    setPreview("");
    setResult(null);
    setError("");
    setDragging(false);
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  };

  const onSelectFile = (selected) => {
    if (!selected) return;

    setFile(selected);
    setError("");
    setResult(null);

    const reader = new FileReader();
    reader.onload = (event) => setPreview(event.target.result);
    reader.readAsDataURL(selected);
  };

  const onDrop = (event) => {
    event.preventDefault();
    setDragging(false);
    const selected = event.dataTransfer.files?.[0];
    if (selected) onSelectFile(selected);
  };

  const handleAnalyze = async () => {
    if (!file) {
      setError("กรุณาเลือกรูปก่อนเริ่มตรวจสอบ");
      return;
    }

    setLoading(true);
    setError("");

    const formData = new FormData();
    formData.append("image", file);

    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        body: formData,
      });

      const data = await response.json();
      if (!response.ok || !data.ok) {
        throw new Error(data.error || "วิเคราะห์ไม่สำเร็จ");
      }

      setResult(data);
    } catch (err) {
      setResult(null);
      setError(err.message || "เกิดข้อผิดพลาด");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="page">
      <div className="mesh"></div>
      <div className="glow glow-left"></div>
      <div className="glow glow-right"></div>

      <main className="shell">
        <section className="hero card">
          <p className="eyebrow">PlateScope OCR</p>
          <h1>ระบบตรวจสอบทะเบียนรถด้วย AI แบบอ่านผลทันที</h1>
          <p className="lead">
            อัปโหลดภาพจากมือถือหรือคอมพิวเตอร์ แล้วให้ระบบสรุปเลขทะเบียน จังหวัด
            ประเภทป้าย และประเภทรถในหน้าผลลัพธ์เดียว
          </p>

          <div className="hero-tags">
            <span>YOLO OCR</span>
            <span>Thai Plates</span>
          </div>
        </section>

        <section className="control card">
          <div className="control-head">
            <div>
              <h2>อัปโหลดภาพป้ายทะเบียนมาวางที่นี่</h2>
              <p>รองรับ JPG, PNG, WEBP และรูปจากกล้องมือถือ</p>
            </div>

            <div className="badges">
              <span className={`model-badge ${bootstrap.model_ready ? "ready" : "not-ready"}`}>
                Model: {modelState}
              </span>
              <span className={`model-badge ${bootstrap.ocr_ready ? "ready" : "not-ready"}`}>
                OCR: {ocrState}
              </span>
            </div>
          </div>

          <label
            className={`dropzone ${dragging ? "dragging" : ""}`}
            onDragOver={(event) => {
              event.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={onDrop}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept=".jpg,.jpeg,.png,.webp"
              onChange={(event) => onSelectFile(event.target.files?.[0])}
              hidden
            />

            <div className="dropzone-icon" aria-hidden="true">
              <svg viewBox="0 0 24 24" fill="none">
                <path d="M12 16V5" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" />
                <path d="M8 9L12 5L16 9" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" />
                <path d="M5 15.5V17C5 18.1046 5.89543 19 7 19H17C18.1046 19 19 18.1046 19 17V15.5" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" />
              </svg>
            </div>

            <div className="dropzone-copy">
              <h3>ลากรูปมาวาง หรือกดเลือกไฟล์</h3>
              <p>ระบบจะอ่านและสรุปผลให้อัตโนมัติ</p>
            </div>

            {preview ? (
              <div className="preview-wrap">
                <img src={preview} alt="preview" className="preview" />
              </div>
            ) : (
              <div className="placeholder">
                <span>ยังไม่มีภาพที่เลือก</span>
              </div>
            )}
          </label>

          <button className="analyze-btn" onClick={handleAnalyze} disabled={loading}>
            {loading ? "กำลังประมวลผล..." : "ตรวจสอบ"}
          </button>

          {error ? (
            <p className="error">{error}</p>
          ) : (
            <p className="helper-text">อัปโหลดภาพให้คมชัดและเห็นป้ายเต็มใบเพื่อผลลัพธ์ที่แม่นยำขึ้น</p>
          )}
        </section>
      </main>

      {result && (
        <div className="result-modal-backdrop" onClick={() => setResult(null)}>
          <section
            className="result-modal"
            onClick={(event) => event.stopPropagation()}
            role="dialog"
            aria-modal="true"
            aria-label="ผลลัพธ์การอ่านป้ายทะเบียน"
          >
            <button
              type="button"
              className="result-close"
              onClick={() => setResult(null)}
              aria-label="ปิดผลลัพธ์"
            >
              ×
            </button>

            <div className="result-image-frame">
              {modalImage ? (
                <img src={modalImage} alt="ภาพป้ายทะเบียน" className="result-image" />
              ) : (
                <div className="result-image-empty">ไม่มีภาพแสดงผล</div>
              )}
            </div>

            <div className="result-plate-block">
              <span className="result-overline">ผลลัพธ์การอ่าน</span>
              <strong>{result.plate_number || "ไม่ระบุ"}</strong>
            </div>

            <div className="result-info-grid">
              <article className="result-info-card">
                <span>จังหวัด</span>
                <strong>{result.province || "ไม่ระบุ"}</strong>
              </article>
              <article className="result-info-card">
                <span>ประเภท</span>
                <strong>{vehicleLabel}</strong>
              </article>
              <article className="result-info-card">
                <span>สีป้าย</span>
                <strong>{plateAppearance}</strong>
              </article>
              <article className="result-info-card">
                <span>การใช้งาน</span>
                <strong>{usageLabel}</strong>
              </article>
            </div>

            <div className="result-footer">
              <span>ความมั่นใจเฉลี่ย {formatPercent(averageConfidence)}</span>
              <button type="button" className="secondary-btn" onClick={resetAll}>
                ตรวจสอบรูปใหม่
              </button>
            </div>
          </section>
        </div>
      )}
    </div>
  );
}

ReactDOM.createRoot(document.getElementById("app")).render(<App />);
