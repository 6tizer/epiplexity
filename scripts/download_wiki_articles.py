#!/usr/bin/env python3
"""Download multi-domain Chinese Wikipedia articles for Phase 4."""
import os, json
from datasets import load_dataset

DOMAIN_KEYWORDS = {
    "历史": ["历史", "朝代", "战争", "古代", "帝国", "王朝"],
    "医学": ["医学", "疾病", "药物", "生理", "解剖", "症状"],
    "法律": ["法律", "宪法", "刑法", "民法", "诉讼", "法庭"],
    "地理": ["地理", "气候", "地形", "河流", "山脉", "海洋"],
    "文学": ["文学", "小说", "诗歌", "作家", "戏剧", "散文"],
    "科学": ["物理", "化学", "生物", "天文", "数学", "原子"],
    "经济": ["经济", "金融", "市场", "贸易", "货币", "投资"],
    "哲学": ["哲学", "逻辑", "伦理", "形而上学", "认识论", "思想"],
}

MIN_TEXT_LEN = 300
MAX_TEXT_LEN = 3000
SAMPLES_PER_DOMAIN = 5

def main():
    print("Loading Chinese Wikipedia dataset (streaming)...")
    ds = load_dataset("fjcanyue/wikipedia-zh-cn",
                       data_files="wikipedia-zh-cn-20260201.json",
                       split="train", streaming=True)

    domain_articles = {d: [] for d in DOMAIN_KEYWORDS}
    total_scanned = 0

    for item in ds:
        total_scanned += 1
        title = item.get("title", "")
        text = item.get("text", "")
        tags = item.get("tags", [])
        
        if not text or len(text) < MIN_TEXT_LEN or len(text) > MAX_TEXT_LEN:
            continue
        
        text_lower = text[:500]
        tag_str = " ".join(tags) if isinstance(tags, list) else str(tags)
        search_text = title + " " + tag_str + " " + text_lower
        
        for domain, keywords in DOMAIN_KEYWORDS.items():
            if len(domain_articles[domain]) >= SAMPLES_PER_DOMAIN:
                continue
            if any(kw in search_text for kw in keywords):
                domain_articles[domain].append({
                    "title": title,
                    "text": text[:2000],
                    "tags": tags[:5] if isinstance(tags, list) else [],
                    "text_len": len(text)
                })
                break
        
        if all(len(v) >= SAMPLES_PER_DOMAIN for v in domain_articles.values()):
            break
        
        if total_scanned % 50000 == 0:
            progress = {d: len(v) for d, v in domain_articles.items()}
            print(f"  Scanned {total_scanned}: {progress}")

    print(f"\nTotal scanned: {total_scanned}")
    print("Domain coverage:")
    for domain, articles in domain_articles.items():
        print(f"  {domain}: {len(articles)} articles")
        for a in articles[:2]:
            print(f"    - {a['title']} ({a['text_len']} chars)")

    out_path = os.path.expanduser("~/epiplexity_demo/phase4_domain_articles.json")
    with open(out_path, 'w') as f:
        json.dump(domain_articles, f, ensure_ascii=False, indent=2)
    print(f"\nSaved to {out_path}")
    print(f"Total articles: {sum(len(v) for v in domain_articles.values())}")

if __name__ == "__main__":
    main()
