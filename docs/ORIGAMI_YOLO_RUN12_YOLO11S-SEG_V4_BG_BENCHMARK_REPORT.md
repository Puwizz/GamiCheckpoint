# รายงานผลการประเมินและเปรียบเทียบ origami_yolo_run12_yolo11s-seg_v4_bg
## (Model Benchmark & False Positive Suppression Report)

**โครงการ:** GamiSenpai (Interactive Origami AI Tutor)  
**ชื่อการทดลอง:** `origami_yolo_run12_yolo11s-seg_v4_bg`  
**เกณฑ์การแบ่ง:** Strict Zero-Leakage Balanced Session Split (Val: session_004 | Test: session_006)

---

## 1. ผลการเปรียบเทียบตัวชี้วัด (Benchmark Comparison)

| ตัวชี้วัด (Metric) | Run 9 (No BG)<br>v1 Balanced | Run 10 (+BG)<br>v2 Balanced | origami_yolo_run12_yolo11s-seg_v4_bg<br>(Current Run) | ผลต่างเทียบ Run 10 | การวิเคราะห์ทางวิศวกรรม |
|---|:---:|:---:|:---:|:---:|---|
| **Val Set Mask mAP50** | 95.44% | 93.82% | **95.63%** | +1.81% | ประเมินบน session_004 (Unseen Bedroom) |
| **Val Set Mask mAP50-95** | 76.50% | 89.13% | **90.43%** | +1.30% | ความคมชัดของขอบ Polygon Mask |
| **Val Set Mask Precision** | 97.64% | 94.70% | **97.82%** | +3.12% | ความแม่นยำ ปราศจาก False Positive |
| **Val Set Mask Recall** | 94.06% | 87.10% | **93.24%** | +6.14% | ความสามารถในการตรวจพบกระดาษ |
| **Test Set Mask mAP50** | 92.75% | 92.40% | **93.73%** | +1.33% | ประเมินบน session_006 (Unseen Glossy Floor) |
| **Test Set Mask mAP50-95** | 71.30% | 82.80% | **84.04%** | +1.24% | คุณภาพ Mask บนพื้นผิวมันสะท้อนแสง |
| **Test Set Mask Precision** | 94.48% | 91.50% | **97.32%** | +5.82% | Precision บนห้องที่ไม่เคยเห็นมาก่อน |
| **Test Set Mask Recall** | 88.10% | 87.20% | **84.35%** | -2.85% | Recall บนห้องที่ไม่เคยเห็นมาก่อน |

---

## 2. ผลการทดสอบการขจัด False Positive บนสิ่งรบกวน (Unseen Background Suppression)

ทดสอบกับตัวอย่าง Background ที่ไม่เคยเห็นในการฝึกสอน (93 ตัวอย่าง; ตัดภาพซ้ำกับ Train ออก 0 ภาพ):

* **Clean Suppression Rate (at Conf = 0.25):** **`100.0%`**
* **Clean Suppression Rate (at Conf = 0.50):** **`100.0%`**
* **Max Confidence Observed บนสิ่งรบกวน:** **`0.00%`**
* **Worst False Positive Case:** `None`

> **Model Selection Note:** การเลือกโมเดล/Hyperparameter ควรอ้างอิงจาก **Val Set (`session_004`)** หรือ Cross-Validation เท่านั้น ไม่ควรเลือก Checkpoint โดยยึด Test Set (`session_006`) หาก Val Set มีประสิทธิภาพลดลง
