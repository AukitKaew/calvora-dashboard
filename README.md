# Calvora AI Analytics Dashboard

Plotly Dash · Multi-page · AIE 324/325 Project

## วิธี Deploy บน Render.com (ฟรี)

### ขั้นตอนที่ 1 — Push ขึ้น GitHub

```bash
# สร้าง repo ใหม่บน github.com ก่อน แล้วรันคำสั่งนี้ในโฟลเดอร์นี้
git init
git add .
git commit -m "initial deploy"
git remote add origin https://github.com/YOUR_USERNAME/calvora-dashboard.git
git push -u origin main
```

### ขั้นตอนที่ 2 — Deploy บน Render

1. ไปที่ https://render.com → สมัคร/Login
2. กด **New +** → **Web Service**
3. เชื่อม GitHub → เลือก repo `calvora-dashboard`
4. ตั้งค่าดังนี้:
   - **Name:** calvora-ai-dashboard (หรืออะไรก็ได้)
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `gunicorn app:server --workers 1 --timeout 120`
   - **Instance Type:** Free
5. กด **Create Web Service**
6. รอ ~3-5 นาที → ได้ URL เช่น `https://calvora-ai-dashboard.onrender.com`

### หมายเหตุ

- Free tier จะ sleep หลัง inactive 15 นาที → ครั้งแรกที่เปิดช้า ~30 วินาที
- ถ้าต้องการให้เร็วตลอด ใช้ Starter plan ($7/เดือน)
- ML pipeline จะ run ตอน startup ครั้งแรก (~1-2 นาที) แล้ว cache ไว้

## รันในเครื่อง

```bash
pip install -r requirements.txt
python app.py
# เปิด http://localhost:8050
```
