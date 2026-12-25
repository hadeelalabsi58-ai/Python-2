import ipaddress
import re
from pathlib import Path
from urllib.parse import urlparse

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "urls.csv"
MODEL_PATH = BASE_DIR / "model.joblib"
SUSPICIOUS_WORDS = ["login", "verify", "account", "update", "secure", "bank", "password", "confirm", "wallet", "signin", "free", "bonus", "gift", "support"]
SHORTENERS = ["bit.ly", "tinyurl.com", "t.co", "is.gd", "ow.ly", "buff.ly"]
FEATURE_NAMES = [
    "url_length", "hostname_length", "path_length", "query_length", "dot_count",
    "hyphen_count", "at_count", "digit_count", "subdomain_count", "has_https",
    "has_ip_address", "has_suspicious_word", "has_shortener", "has_port",
    "has_encoded_chars", "double_slash_in_path"
]


def extract_features(url):
    parsed = urlparse(url if "://" in url else "http://" + url)
    host = parsed.hostname or ""
    full_lower = url.lower()
    try:
        ipaddress.ip_address(host)
        has_ip = 1
    except ValueError:
        has_ip = 0
    try:
        parsed.port
        has_port = int(parsed.port is not None)
    except ValueError:
        has_port = 1
    labels = host.split(".")
    path_and_query = parsed.path + "?" + parsed.query
    return {
        "url_length": len(url),
        "hostname_length": len(host),
        "path_length": len(parsed.path),
        "query_length": len(parsed.query),
        "dot_count": url.count("."),
        "hyphen_count": url.count("-"),
        "at_count": url.count("@"),
        "digit_count": sum(ch.isdigit() for ch in url),
        "subdomain_count": max(0, len(labels) - 2),
        "has_https": int(parsed.scheme.lower() == "https"),
        "has_ip_address": has_ip,
        "has_suspicious_word": int(any(word in full_lower for word in SUSPICIOUS_WORDS)),
        "has_shortener": int(any(shortener in host.lower() for shortener in SHORTENERS)),
        "has_port": has_port,
        "has_encoded_chars": int(bool(re.search(r"%[0-9a-fA-F]{2}", url))),
        "double_slash_in_path": int("//" in path_and_query),
    }


def load_model():
    if MODEL_PATH.exists():
        saved = joblib.load(MODEL_PATH)
        return saved["model"], saved["metrics"], FEATURE_NAMES

    data = pd.read_csv(DATA_PATH)
    X = pd.DataFrame([extract_features(url) for url in data["url"]], columns=FEATURE_NAMES)
    y = data["label"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    model = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "accuracy": round(accuracy_score(y_test, predictions), 4),
        "precision": round(precision_score(y_test, predictions, zero_division=0), 4),
        "recall": round(recall_score(y_test, predictions, zero_division=0), 4),
        "f1": round(f1_score(y_test, predictions, zero_division=0), 4),
        "test_size": int(len(y_test)),
        "dataset_size": int(len(data)),
    }
    joblib.dump({"model": model, "metrics": metrics}, MODEL_PATH)
    return model, metrics, FEATURE_NAMES


def analyze_url(url, model, feature_names):
    features = extract_features(url)
    row = pd.DataFrame([[features[name] for name in feature_names]], columns=feature_names)
    probabilities = model.predict_proba(row)[0]
    classes = list(model.classes_)
    phishing_probability = float(probabilities[classes.index(1)])
    label = "مشبوه" if phishing_probability >= 0.5 else "آمن حسب النموذج"

    explanations = {
        "url_length": (features["url_length"] >= 75, "طول الرابط كبير"),
        "hostname_length": (features["hostname_length"] >= 35, "اسم النطاق طويل"),
        "dot_count": (features["dot_count"] >= 4, "عدد النقاط في الرابط مرتفع"),
        "hyphen_count": (features["hyphen_count"] >= 2, "وجود عدة شرطات في الرابط"),
        "at_count": (features["at_count"] > 0, "وجود الرمز @ داخل الرابط"),
        "digit_count": (features["digit_count"] >= 7, "وجود عدد كبير من الأرقام"),
        "subdomain_count": (features["subdomain_count"] >= 3, "وجود نطاقات فرعية متعددة"),
        "has_ip_address": (features["has_ip_address"] == 1, "استخدام عنوان IP بدلاً من اسم نطاق"),
        "has_suspicious_word": (features["has_suspicious_word"] == 1, "وجود كلمات شائعة في روابط التصيد"),
        "has_shortener": (features["has_shortener"] == 1, "استخدام خدمة اختصار روابط"),
        "has_port": (features["has_port"] == 1, "تحديد منفذ غير افتراضي في الرابط"),
        "has_encoded_chars": (features["has_encoded_chars"] == 1, "وجود أحرف مشفرة في الرابط"),
        "double_slash_in_path": (features["double_slash_in_path"] == 1, "وجود شرطات مائلة مزدوجة في المسار"),
        "has_https": (features["has_https"] == 0, "الرابط لا يستخدم HTTPS"),
    }
    reasons = [description for key, (condition, description) in explanations.items() if condition]
    if not reasons:
        reasons = ["لم تظهر الخصائص الشكلية البسيطة المحددة في هذا الفحص."]
    return {
        "label": label,
        "confidence": round(max(phishing_probability, 1 - phishing_probability) * 100, 2),
        "phishing_probability": round(phishing_probability * 100, 2),
        "reasons": reasons,
        "features": features,
    }
