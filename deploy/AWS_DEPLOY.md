# AWS EC2 Free-Tier Deployment Checklist
**Sentiment Classification System — serve the Colab-trained model on a free EC2 t3.micro.**

The server only SERVES predictions. It loads `models/sentiment_model.keras` +
`models/tokenizer.pkl` (trained on Colab) and never retrains.

---

## 0. Prerequisites (do once, on your PC)
- [ ] Both trained artifacts are in `models/`:
      `models/sentiment_model.keras` and `models/tokenizer.pkl`
      (rename `sentiment_model (1).keras` -> `sentiment_model.keras`).
- [ ] Push the project (WITH the two model files) to a GitHub repo. They are ~11 MB,
      so committing them is fine — that is how they reach the server.

```powershell
cd F:\ProITBridge\NLP_Projects\sentiment_classification_system
git init
git add .
git commit -m "Sentiment classification system + trained model"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/sentiment_classification_system.git
git push -u origin main
```

---

## 1. Launch the EC2 instance (AWS Console)
- [ ] EC2 -> **Launch instance**
- [ ] Name: `sentiment-api`
- [ ] AMI: **Ubuntu Server 24.04 LTS**
- [ ] Instance type: **t3.micro** (Free tier eligible)
- [ ] Key pair: **Create new key pair** -> download `sentiment-key.pem` (keep it safe)
- [ ] Network settings -> **Edit** -> add these inbound security-group rules:
      - SSH    | TCP | port **22**   | Source: **My IP**
      - Custom TCP | TCP | port **8000** | Source: **Anywhere (0.0.0.0/0)**
- [ ] **Launch instance**, then open it and copy its **Public IPv4 address**.

---

## 2. Connect over SSH (from your PC)
On Windows PowerShell, from the folder that has the .pem file:

```powershell
# lock down the key file permissions (first time only)
icacls sentiment-key.pem /inheritance:r
icacls sentiment-key.pem /grant:r "$($env:USERNAME):(R)"

# connect (replace with your instance's public IP)
ssh -i sentiment-key.pem ubuntu@YOUR_EC2_PUBLIC_IP
```
Type `yes` if asked about authenticity. You are now ON the server.

---

## 3. Set up the server (run ON the EC2 box)

### 3a. Add a 2 GB swapfile (critical on 1 GB RAM so TensorFlow can load)
```bash
sudo fallocate -l 2G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
free -h        # confirm you see 2.0Gi of swap
```

### 3b. Install Python + git, clone the repo, install dependencies
```bash
sudo apt-get update -y
sudo apt-get install -y python3-venv python3-pip git

cd /home/ubuntu
git clone https://github.com/YOUR_USERNAME/sentiment_classification_system.git
cd sentiment_classification_system

python3 -m venv .venv
. .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 3c. Quick sanity check that the model loads
```bash
python -c "from src.serve.predictor import Predictor; print(Predictor().predict('a brilliant and moving film'))"
```
Expect something like: `{'sentiment': 'positive', 'confidence': 0.9, ...}`

---

## 4. Run the API as a service (so it stays up after you log out)
```bash
sudo cp deploy/sentiment-api.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now sentiment-api
sudo systemctl status sentiment-api      # should show: active (running)
```
If status is not "active", check logs with:
```bash
journalctl -u sentiment-api -n 50 --no-pager
```

---

## 5. Test it (from anywhere)
Open in a browser:
```
http://YOUR_EC2_PUBLIC_IP:8000/docs
```
Or from any terminal:
```bash
curl -X POST http://YOUR_EC2_PUBLIC_IP:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "this movie was absolutely brilliant"}'
```
Expect: `{"text": "...", "sentiment": "positive", "confidence": 0.9...}`

Your model is now live on the public internet, on the free tier.

---

## 6. Stay free — guardrails & teardown
- [ ] **Billing alarm**: AWS Console -> Billing and Cost Management -> Budgets ->
      create a $1 monthly budget that emails you if exceeded.
- [ ] Use only ONE t3.micro (bigger instance types are not free).
- [ ] When the demo is over:
      - **Stop** the instance (keeps it, near-zero cost): EC2 -> Instance state -> Stop
      - or **Terminate** it (deletes it, no further cost): Instance state -> Terminate
- [ ] Keep SSH (22) limited to **My IP**; only port 8000 is public, and you can
      remove that rule when you are done.

---

## Updating later
After retraining on Colab and pushing new artifacts to GitHub:
```bash
cd /home/ubuntu/sentiment_classification_system
git pull
sudo systemctl restart sentiment-api
```
