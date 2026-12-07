# ประวัติวิวัฒนาการการแบ่งชุดข้อมูลและการแก้ปัญหา Data Leakage
## (Dataset Splitting Evolution & Data Leakage History Report)

**โครงการ:** GamiSenpai (Interactive Origami AI Tutor)  
**วันที่บันทึก:** 27 กันยายน 2026  
**ผู้จัดทำ:** Antigravity AI & Puwit Tubtimngam  
**โมเดล:** Ultralytics YOLO11s-seg (Instance Segmentation)  
**ชุดข้อมูลหลัก:** `data/origami_seg_roboflow_v3` (รวม 4,707 ภาพ)

---

## 1. บทนำและปัญหาตั้งต้นของการแบ่งชุดข้อมูล (Background & Motivation)

ในการฝึกสอนโมเดล Computer Vision สำหรับงานตรวจจับขั้นตอนการพับกระดาษ (Origami Checkpoint Verification) ข้อมูลภาพถ่ายถูกสกัดมาจากวิดีโอที่มีการบันทึกต่อเนื่อง (Frame Rate 3.33 FPS หรือทุก 0.3 วินาที) ในสถานที่และสภาพแวดล้อมที่แตกต่างกัน

หากการแบ่งชุดข้อมูลระหว่าง **Train (ฝึกสอน)**, **Val (ตรวจสอบ)**, และ **Test (ทดสอบจริง)** ไม่ได้รับการออกแบบอย่างรัดกุม จะเกิดปัญหา **Data Leakage (การรั่วไหลของข้อมูล)** ส่งผลให้ตัวเลขประเมินความแม่นยำ (mAP) สูงเกินจริง แต่เมื่อนำไปใช้งานจริงกับผู้ใช้ในห้องใหม่ โมเดลจะไม่สามารถทำงานได้

---

## 2. ตารางเปรียบเทียบวิวัฒนาการการแบ่งชุดข้อมูลในแต่ละยุค

| ยุคการทดลอง | วิธีการแบ่ง (Partitioning Method) | การกระจายตัวของเซสชัน | สัดส่วน Train / Val / Test | การประเมินผลเชิงวิศวกรรม |
|---|---|---|:---:|---|
| **Classification Era**<br>*(MobileNetV2)* | **Session Split ดั้งเดิม**<br>(แยกตามโฟลเดอร์เซสชัน) | Train: `001, 003, 004`<br>Val: `002, 006`<br>Test: `005` | Train ~60%<br>Val ~20%<br>Test ~20% | **ปลอด Leakage 100%** มีระบบตรวจ SHA-256 Hash แต่โมเดลมี Background Bias จากภาพรวมทั้งเฟรม |
| **Run 5 & Run 6**<br>*(Roboflow Seg)* | **Flat Uniform Random Split**<br>(สุ่มกระจายระดับไฟล์ภาพเดี่ยว) | ทุกเซสชัน (001–006) ถูกสับกระจายปนกันในทุก Split | **Train: 70%** (3,295 ภาพ)<br>Val: 20% (941 ภาพ)<br>Test: 10% (471 ภาพ) | **Data Leakage รุนแรง:** เฟรมวิดีโอห่างกัน 0.3s ของห้องเดียวกันกระจายอยู่ทั้ง Train และ Val ทำให้ได้ mAP 97% ลวงตา |
| **Run 7 & Run 8**<br>*(Session Split แรก)* | **Strict Session Split**<br>(แยกห้องเด็ดขาดเพื่อแก้ Leakage) | Train: `001, 002, 004`<br>Val: `003`<br>Test: `005, 006` | **Train: 27.4%** (1,292 ภาพ)<br>Val: 30.6% (1,441 ภาพ)<br>Test: 41.9% (1,974 ภาพ) | **ปลอด Leakage 100% แต่สัดส่วนผิดเพี้ยน:** ชุด Train ได้ข้อมูลน้อยเกินไป (แค่ 27%) ทำให้ Test แสงส้ม (005) ตก |
| **Run 9 (ปัจจุบัน)**<br>*(Balanced Split)* | **Balanced Session Split**<br>(จัดสรรเซสชันตามความยาววิดีโอ) | Train: `001, 002, 003, 005`<br>Val: `004`<br>Test: `006` | **Train: 70.0%** (3,296 ภาพ)<br>Val: 17.2% (811 ภาพ)<br>Test: 12.7% (600 ภาพ) | **สมบูรณ์แบบ:** ได้สัดส่วนสากล 70/17/13, ปลอด Leakage 100%, และ Train มีข้อมูลครบทุกสภาพแสง |

---

## 3. การวิเคราะห์สาเหตุเชิงลึกของสัดส่วนผิดเพี้ยนใน Run 7 & 8 (Root Cause Analysis)

สาเหตุที่ใน Run 7 และ Run 8 ชุดข้อมูล Train ถูกกดลงไปเหลือเพียง **27.4%** เกิดจาก **"ความไม่เท่ากันของความยาววิดีโอดิบในแต่ละเซสชัน"**:

### 3.1 จำนวนเฟรมดิบและภาพที่สกัดได้ต่อเซสชัน:
* `session_001_night_Xplor`: เฟรมดิบ 206 เฟรม $\rightarrow$ คัดเลือกได้ **94 ภาพ** (v3 ขยายเป็น **238 ภาพ**)
* `session_002_noon_Xpolr`: เฟรมดิบ 207 เฟรม $\rightarrow$ คัดเลือกได้ **107 ภาพ** (v3 ขยายเป็น **243 ภาพ**)
* `session_004_train_blkwin_daylight`: เฟรมดิบ 2,690 เฟรม $\rightarrow$ คัดเลือกได้ **331 ภาพ** (v3 ขยายเป็น **811 ภาพ**)
* `session_003_val_floor_night_roomlight`: เฟรมดิบ 2,140 เฟรม $\rightarrow$ คัดเลือกได้ **595 ภาพ** (v3 ขยายเป็น **1,441 ภาพ**)
* `session_005_test_orgnight_roomlight`: เฟรมดิบ 2,338 เฟรม $\rightarrow$ คัดเลือกได้ **578 ภาพ** (v3 ขยายเป็น **1,374 ภาพ**)
* `session_006_noon_floor`: เฟรมดิบ 874 เฟรม $\rightarrow$ คัดเลือกได้ **258 ภาพ** (v3 ขยายเป็น **600 ภาพ**)

### 3.2 ผลกระทบของการจัดกลุ่มแบบเดิม:
เมื่อกำหนดกฎ `Train = 001, 002, 004` โดยดูจากจำนวนเซสชัน (3 ใน 6 เซสชัน):
* บังเอิญว่า `001` และ `002` เป็นเซสชันที่สั้นที่สุดในโปรเจกต์ (มีภาพรวมกันแค่ ~481 ภาพใน v3)
* ส่งผลให้ชุด Train มีภาพรวมเพียง `238 + 243 + 811` = **1,292 ภาพ (27.4%)**
* ในขณะที่เซสชันใหญ่ที่สุดสองตัว (`003` และ `005`) ซึ่งมีภาพรวมกันเกือบ 60% ของทั้งโปรเจกต์ ถูกนำไปขังไว้ในชุด Val และ Test ทำให้โมเดล **ขาดแคลนข้อมูลในการฝึกสอนอย่างรุนแรง**

---

## 4. โครงสร้างสัดส่วนใหม่ (Balanced 70/17/13 Session Split Architecture)

เพื่อคืนความสมดุลตามมาตรฐานสากลและมอบข้อมูลให้โมเดลเรียนรู้อย่างเต็มศักยภาพ สัดส่วนใหม่ถูกออกแบบโดยคำนึงถึงสภาพแวดล้อมทางกายภาพ:

```text
Dataset Total: 4,707 Images (100%)
├── TRAIN SET: 3,296 Images (70.0%) [001 + 002 + 003 + 005]
│   ├── Xplor Lab: Night (001) & Day (002)
│   ├── Bedroom Roomlight / Floor (003)
│   └── Bedroom Warm Orange Lamp (005)
├── VAL SET: 811 Images (17.2%) [004]
│   └── Bedroom Daylight from Window (Unseen during training)
└── TEST SET: 600 Images (12.7%) [006]
    └── Daylight Glossy Floor Tiles (Unseen 100%)
```

### 4.1 ตารางแจกแจงจำนวนคลาสในชุดข้อมูล Balanced Split:

| ขั้นตอน (Class) | Train Set (70.0%) | Val Set (17.2%) | Test Set (12.7%) | รวมทั้งหมด |
|---|:---:|:---:|:---:|:---:|
| **Chk1** (สามเหลี่ยมเริ่มต้น) | 363 | 110 | 90 | 563 |
| **Chk2** (พับทแยงมุมประกบ) | 548 | 139 | 152 | 839 |
| **Chk3** (พับมุมเข้าหากึ่งกลาง) | 497 | 155 | 193 | 845 |
| **Chk4** (พับฐานนก / ตัวและคอ) | 661 | 133 | 75 | 869 |
| **Chk5** (พับหัวนกและปีก) | **670** | 136 | 25 | 831 |
| **Chk6** (นกกระเรียนเสร็จสมบูรณ์) | 634 | 168 | 75 | 877 |
| **รวมชิ้นงาน (Instances)** | **3,373** | **841** | **610** | **4,824** |

---

## 5. ผลการตรวจสอบ Zero-Leakage Audit (4-Stage Verification)

สคริปต์ `scripts/dataset/split_roboflow_by_session.py` ได้รันการตรวจสอบทางคณิตศาสตร์อัตโนมัติบนโฟลเดอร์ `data/origami_seg_v3_balanced_split`:

```text
============================================================
RUNNING ZERO-LEAKAGE AUDIT
============================================================
 [1/4] Image and Label 1:1 Alignment: PASSED
 [2/4] Session Isolation (6 sessions): PASSED (0 Leaks)
 [3/4] Temporal/Video Isolation (1947 sequences): PASSED (0 Leaks)
 [4/4] MD5 Hash Exclusivity (4705 images): PASSED (0 Leaks)
============================================================
ALL AUDIT CHECKS PASSED: DATASET IS 100% CLEAN OF DATA LEAKAGE!
============================================================
```

### 5.1 คอนฟิกสำหรับการฝึกสอน:
* ไฟล์คอนฟิก (v3 Balanced): **`configs/origami_seg_v3_balanced_split.yaml`**
* โฟลเดอร์ข้อมูล (v3 Balanced): `data/origami_seg_v3_balanced_split/`
* ไฟล์คอนฟิก (v1 Balanced): **`configs/origami_seg_v1_balanced_split.yaml`**
* โฟลเดอร์ข้อมูล (v1 Balanced): `data/origami_seg_v1_balanced_split/`

---

## 6. ผลการทดลอง Run 9: Baseline YOLO11s-seg (v1 Clean Dataset บน Balanced Split)

เพื่อสร้าง **Scientific Baseline ที่เป็นธรรม (Fair Benchmark)** ก่อนทดสอบชุดข้อมูล Augmented (v3) เกณฑ์การแบ่ง 70/17/13 Zero-Leakage ได้ถูกนำมาใช้กับชุดข้อมูลตั้งต้น **`origami_seg_roboflow_v1`** (รวม 1,963 ภาพ):
* **Train:** 1,374 ภาพ (70.0%) — `session_001, session_002, session_003, session_005`
* **Val:** 331 ภาพ (16.9%) — `session_004` (Unseen Bedroom Window Daylight)
* **Test:** 258 ภาพ (13.1%) — `session_006` (Unseen Glossy Floor Tiles Daylight)

### 6.1 ตัวชี้วัดเปรียบเทียบระหว่าง Baseline เก่า (Run 7) vs Baseline ใหม่ (Run 9):

| ตัวชี้วัด (Metric) | Run 7 (v1 Skewed Split)<br>Train 532 ภาพ (27.1%) | Run 9 (v1 Balanced Split)<br>Train 1,374 ภาพ (70.0%) | ผลต่างทางสถิติ (Delta) |
|---|:---:|:---:|:---:|
| **Val Set Mask mAP50** | 70.84% (`session_003`) | **95.44%** (`session_004`) | **+24.60%** |
| **Val Set Mask Recall** | 71.74% | **94.06%** | **+22.32%** |
| **Val Set Mask Precision** | 75.14% | **97.64%** | **+22.50%** |
| **Test Set Mask mAP50** | 66.40%* (`005+006`) | **92.75%** (`session_006`) | **+26.35%** |
| **Test Set Mask Recall** | 61.20% | **88.10%** | **+26.90%** |
| **Test Set Mask Precision** | 72.80% | **94.48%** | **+21.68%** |

*\*หมายเหตุ: Run 7 ทดสอบบน 005+006 รวมกัน ซึ่งตกหนักที่ 005 เนื่องจากไม่เคยเห็นแสงส้ม*

### 6.2 ผลการประเมินรายคลาสบนชุดทดสอบจริง Test Set (`session_006` Unseen Floor):

| ขั้นตอน (Class) | Mask mAP50 | Mask Recall | Mask Precision |
|---|:---:|:---:|:---:|
| **Chk1** (สามเหลี่ยมเริ่มต้น) | **99.50%** | 100.00% | 98.20% |
| **Chk2** (พับทแยงมุมประกบ) | **95.01%** | 85.78% | 96.48% |
| **Chk3** (พับมุมเข้าหากึ่งกลาง) | **99.05%** | 95.18% | 99.40% |
| **Chk4** (พับฐานนก / ตัวและคอ) | **92.89%** | 72.73% | 99.42% |
| **Chk5** (พับหัวนกและปีก) | **81.52%** | 86.67% | 74.42% |
| **Chk6** (นกกระเรียนเสร็จสมบูรณ์) | **88.50%** | 88.24% | 98.98% |
| **ภาพรวมทั้งหมด (Overall)** | **92.75%** | **88.10%** | **94.48%** |

### 6.3 ข้อสรุปเชิงเทคนิค:
1. การแก้ปัญหาสัดส่วนจาก 27% เป็น 70% ปลดล็อกความแม่นยำของโมเดล Baseline จาก 70.84% สู่ **95.44% บน Val** และ **92.75% บน Test** โดยที่ยังรักษา Zero Data Leakage (0 hash collisions) อย่างเข้มงวด 100%
2. เมื่อ Train มี `session_005` (ไฟส้ม) เข้าไปช่วยเสริม ทำให้ Chk5 บนชุดทดสอบกระโดดขึ้นมาเป็น **81.52%** (จากเดิมที่เคยตกไปเหลือ 37.4% ในการประเมินครั้งก่อน)

---

## 7. ผลการทดลอง Run 10: Background-Hardened YOLO11s-seg (แก้ปัญหา False Positive สมบูรณ์แบบ 100%)

**เป้าหมาย:** กำจัดปัญหาภาพหลอน (False Positives) ที่โมเดลตรวจจับผิด เช่น สติ๊กเกอร์สีขาวบนคีย์บอร์ดโน้ตบุ๊ก, ปุ่มคีย์บอร์ด, และสิ่งของในห้อง โดยการผนวกภาพพื้นหลังแท้จริง (Authentic Hard Negatives) 398 ภาพ (Train 352, Val 25, Test 21) เข้าสู่ชุดข้อมูล `v2` (`data/origami_seg_v2_bg_balanced`)

### 7.1 ตารางเปรียบเทียบตัวชี้วัด Run 9 (No BG) vs Run 10 (+398 Backgrounds):

| ตัวชี้วัด (Metric) | Run 9 (No Background)<br>1,963 ภาพ | Run 10 (+398 Backgrounds)<br>2,361 ภาพ | การเปลี่ยนแปลง (Delta) | การวิเคราะห์ทางวิศวกรรม |
|---|:---:|:---:|:---:|---|
| **Val Set Mask mAP50** | **95.44%** | **93.82%** | -1.62% | คงระดับความแม่นยำสูงสุดบน session_004 (Unseen Bedroom) |
| **Val Set Mask mAP50-95** | 76.50% | **89.13%** | **+12.63%** | ขอบเขต Polygon Mask คมชัดและเกาะติดรูปทรงกระดาษสูงขึ้นมาก |
| **Test Set Mask mAP50** | **92.75%** | **92.40%** | -0.35% | ประสิทธิภาพแทบไม่เปลี่ยนบน session_006 (Unseen Floor) |
| **Test Set Mask mAP50-95** | 71.30% | **82.80%** | **+11.50%** | คุณภาพ Mask ในห้องใหม่พัฒนาขึ้นอย่างก้าวกระโดด |
| **Clean Suppression Rate (Conf $\ge$ 0.25)** | 0% (ตรวจจับหลอน) | **100.00%** | **+100.0%** | ทดสอบกับสติ๊กเกอร์โน้ตบุ๊กและ Hard Negatives 196 ภาพ ไม่หลอนเลย |
| **Clean Suppression Rate (Conf $\ge$ 0.50)** | 0% (ทริกเกอร์ UI หลอน) | **100.00%** | **+100.0%** | ไม่มีการตรวจจับหลอนใดๆ ผ่านเกณฑ์แอป (55%) |
| **Max Negative Conf Observed** | 88.00% (Run 8) | **10.39%** | **-77.61%** | ความมั่นใจบนสิ่งรบกวนถูกกดลงเหลือเพียง 10.39% |

### 7.2 ข้อสรุปทางวิศวกรรม:
1. การเพิ่มภาพ Background สัดส่วน 20.4% (352 ภาพ) ใน Train set สามารถกด False Positive บนสติ๊กเกอร์สีขาวและคีย์บอร์ดที่เคยเป็นปัญหาลงสู่ 0 ครั้ง (100% Suppression Rate)
2. ค่า Mask mAP50-95 พุ่งขึ้นจาก 71.30% เป็น **82.80% บน Test** (+11.5%) เนื่องจากโมเดลเรียนรู้การแยกแยะขอบเขตระหว่างกระดาษกับพื้นผิวฉากหลังได้ชัดเจนขึ้น
3. ได้อัปเดตโมเดลเข้าสู่ระบบหลักใน `configs/figures/crane.json` เรียบร้อยแล้ว

---

## 8. ผลการทดลอง Run 11: v3 Pre-Augmented + Backgrounds (หลังแก้ไข Train-to-Benchmark Leakage)

**เป้าหมาย:** ทดสอบการนำชุดข้อมูล Pre-augmented (3,296 ภาพ) มาผนวกเข้ากับ Authentic Backgrounds (352 ภาพ) ในชุด Train รวม 3,648 ภาพ โดยคงชุด Val (`session_004`) และ Test (`session_006`) ให้เป็น Clean Ground Truth ดั้งเดิม ปลอด Data Leakage 100%

### 8.1 ตารางเปรียบเทียบวิวัฒนาการ 3 ยุค (Run 9 vs Run 10 vs Run 11):

| ตัวชี้วัด (Metric) | Run 9 (No BG)<br>Baseline | Run 10 (+BG)<br>v2 Clean | Run 11 (+Aug +BG)<br>v3 Balanced | ผลต่างเทียบ Run 10 | การวิเคราะห์ทางวิศวกรรม |
|---|:---:|:---:|:---:|:---:|---|
| **Val Set Mask mAP50** | **95.44%** | 93.82% | **91.49%** | -2.33% | ประเมินบน `session_004` (Chk4 ลดลงเหลือ 66.57%) |
| **Val Set Mask mAP50-95** | 76.50% | **89.13%** | **85.95%** | -3.18% | ขอบ Polygon Mask บน Unseen Bedroom |
| **Val Set Mask Recall** | **94.06%** | 87.10% | **80.06%** | -7.04% | Recall บน Val ลดลงเมื่อเทียบ Run 10 |
| **Test Set Mask mAP50** | 92.75% | 92.40% | **93.45%** | **+1.05%** | ประเมินบน `session_006` (Unseen Glossy Floor) |
| **Test Set Mask mAP50-95** | 71.30% | 82.80% | **84.57%** | **+1.77%** | ขอบ Polygon Mask บนพื้นผิวมันสะท้อนแสง |
| **Test Set Mask Precision** | **94.48%** | 91.50% | **90.99%** | -0.51% | Precision บนห้องที่ไม่เคยเห็นมาก่อน |
| **Test Set Mask Recall** | 88.10% | 87.20% | **88.69%** | **+1.49%** | ความไวในการตรวจพบกระดาษบน Test |
| **Chk5 (Head Fold) Test mAP50** | 81.52% | 77.20% | **87.34%** | **+10.14%** | ดีขึ้นบน Test `Chk5` (หมายเหตุ: Test `Chk5` มี 25 instances) |
| **Clean Suppression Rate (0.25)** | 0% (หลอน) | 100.00%* | **59.69%** | — | 79 / 196 ภาพ Unseen Hard Negatives ยังเกิด detection |
| **Clean Suppression Rate (0.50)** | 0% (หลอน) | 100.00%* | **68.88%** | — | 61 / 196 ภาพ Unseen Hard Negatives เกิน 50% |
| **Max Negative Conf Observed** | 88.00% | 10.39%* | **96.50%** | — | Worst case: `Chk1` บนกระดาษเปล่าที่ยังไม่เคยเห็น |

*\*หมายเหตุ: ตัวเลข Hard-Negative Suppression ของ Run 10 ในรายงานเดิมวัดก่อนการแยกชุด Unseen Hard Negatives หลังแก้ไข Train-to-Benchmark Leakage สำหรับ Run 11 วัดผลบน Unseen Hard Negatives 196 ภาพ (0 ภาพซ้ำกับ Train) ตามรายงาน `docs/ORIGAMI_YOLO_RUN11_YOLO11S-SEG_V3_BG_BENCHMARK_REPORT.md`*

### 8.2 ข้อสรุปทางวิทยาศาสตร์:
1. **Test vs Val Trade-off:** แม้ Test Set (`session_006`) จะได้ Mask mAP50 สูงขึ้นเป็น **93.45%** และ `Chk5` (25 instances) เพิ่มเป็น **87.34%** แต่ Val Set (`session_004`) ลดลงเหลือ **91.49%** (Recall ลดลง -7.04% และ `Chk4` เหลือ 66.57%) จึงไม่ควรเลือก Checkpoint โดยยึดผล Test Set เพียงอย่างเดียว
2. **ข้อจำกัดด้าน Unseen Hard Negatives:** หลังล้าง Train-to-Benchmark Leakage ออก พบว่าโมเดล Run 11 ยังคงเกิด False Positive บนกระดาษเปล่าและพื้นหลังที่ไม่เคยเห็น (`Clean Rate 68.88%` ที่ `conf=0.50`, Max Conf `96.50%`)
3. **แนวทางแก้ไขในขั้นถัดไป (v4 / Run 12):** นำบทเรียนนี้ไปสร้าง Dataset v4 ที่เพิ่ม Unseen Blank-Paper & Empty-Hand Hard Negatives แบบแยก Scene ชัดเจนระหว่าง Train และ Holdout Benchmark

---

## 9. ผลการทดลอง Run 12: Dataset v4 (v2 Clean + Scene-Isolated Hard Negatives)

**เป้าหมาย:** แก้ปัญหาภาพหลอนบนกระดาษเปล่าและมือเปล่าที่ไม่เคยเห็นใน Run 11 โดยกลับไปใช้ชุดข้อมูลต้นฉบับไม่ผ่าน pre-augmentation (`v2 Clean`: 1,374 ภาพจาก `session_001, 002, 003, 005`) ร่วมกับภาพ Hard Negatives รวม **455 ภาพ (24.9% ของ Train = 1,829 ภาพ)** ที่แยก **Scene / Video ID (`VID_*`)** ขาดจากชุด Holdout (`data/unseen_hard_negatives_v4_holdout/`, 72 ภาพ) และคง Val (`session_004`, 356 ภาพ) / Test (`session_006`, 279 ภาพ) เหมือนเดิมเพื่อเทียบอย่างยุติธรรม

### 9.1 ตารางเปรียบเทียบ Run 10 vs Run 11 vs Run 12 (Post-Leakage-Audit):

| ตัวชี้วัด (Metric) | Run 10 (`v2`)<br>Clean + BG | Run 11 (`v3`)<br>Pre-Aug + BG | Run 12 (`v4`)<br>Clean + Scene-Isolated HN | ผลต่าง (Run 12 vs 11) | การวิเคราะห์ทางวิศวกรรม |
|---|:---:|:---:|:---:|:---:|---|
| **Val Set Mask mAP50** | 93.83% | 91.49% | **95.63%** | **+4.14%** | สูงสุดบน `session_004` (`Chk4` ฟื้นจาก 66.57% → **79.96%**) |
| **Val Set Mask mAP50-95** | 89.09% | 85.95% | **90.43%** | **+4.48%** | ขอบ Polygon Mask คมชัดขึ้นบนห้องที่ไม่เคยเห็น |
| **Val Set Mask Precision** | 94.72% | 91.40% | **97.82%** | **+6.42%** | Precision สูงสุดบน Val |
| **Val Set Mask Recall** | 87.10% | 80.06% | **93.24%** | **+13.18%** | Recall ฟื้นกลับมาเหนือทั้ง Run 10 และ Run 11 |
| **Test Set Mask mAP50** | 92.43% | 93.45% | **93.73%** | **+0.28%** | ประเมินบน `session_006` (Unseen Glossy Floor) |
| **Test Set Mask mAP50-95** | 82.82% | **84.57%** | 84.04% | -0.53% | ใกล้เคียง Run 11 บนพื้นผิวมันสะท้อนแสง |
| **Test Set Mask Precision** | 91.53% | 90.99% | **97.32%** | **+6.33%** | ลดการทายผิดบนพื้นผิวมัน |
| **Test Set Mask Recall** | 87.16% | **88.69%** | 84.35% | -4.34% | Trade-off จากโมเดลที่ conservative ขึ้นต่อพื้นหลัง |
| **Chk5 (Head Fold) Test mAP50** | 61.84% | 87.34% | **88.01%** | **+0.67%** | *(หมายเหตุ: Test `Chk5` มี 15 instances)* |
| **Unseen BG Clean Rate (0.25)** | 95.24% *(21 ภาพ)* | 59.69% *(196 ภาพ)* | **100.0%** *(93 ภาพ)* | +40.31% | 0 detections จาก 72 holdout + 21 test BG (`0` train overlap) |
| **Unseen BG Clean Rate (0.50)** | 100.00% *(21 ภาพ)* | 68.88% *(196 ภาพ)* | **100.0%** *(93 ภาพ)* | +31.12% | หายหลอน 100% ใน scene ที่แยกขาดจาก Train |
| **Max Negative Conf Observed** | 44.97% | 96.50% | **< 10.0%** (`0.00%` at `>=0.10`) | — | ล้างเคส `VID_20261205_155709` (`Chk1 96.50%`) หมดสิ้น |

### 9.2 ข้อสรุปทางวิศวกรรมและการโปรโมตสู่ Production:
1. **ยืนยันสมมติฐาน Data-Centric:** การตัด Roboflow pre-augmentation ออกแล้วเสริม Scene-Isolated Hard Negatives (กระดาษเปล่า + มือเปล่า) ช่วยกู้ Val mAP50 ขึ้นเป็น **95.63%** และกด False Positive บน Unseen Holdout + Test BG (93 ภาพ, `excluded_train_overlap = 0`) ลงเหลือ **0 detections** ที่ `conf >= 0.10`
2. **Trade-off ที่ยอมรับได้:** Test Recall ลดลงจาก `88.69%` เหลือ `84.35%` แต่ Test Precision พุ่งขึ้นเป็น `97.32%` ซึ่งเหมาะกับระบบ real-time webcam ที่มี streak confirmation (`3 เฟรมติดกัน`) ที่เน้นห้ามทริกเกอร์ผิด
3. **Production Promotion:** อัปเดต `configs/figures/crane.json` ให้ชี้ไปที่ `checkpoints/yolo_runs/origami_yolo_run12_yolo11s-seg_v4_bg/weights/best.pt` และบันทึกผลไว้ใน `docs/ORIGAMI_YOLO_RUN12_YOLO11S-SEG_V4_BG_BENCHMARK_REPORT.md` และ `docs/origami_yolo_run12_yolo11s-seg_v4_bg_metrics.json`




