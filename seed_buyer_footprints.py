from __future__ import annotations

from src.pipeline.buyer_footprint_memory import add_buyer_footprint, init_buyer_memory


SEED_FOOTPRINTS = [
    {
        "doc_id": "buyer-seed-reliable-suppliers",
        "text": "Buyer prefers reliable suppliers over lowest cost.",
        "category": "general",
        "type": "vendor_preference",
        "priority": 4,
    },
    {
        "doc_id": "buyer-seed-low-moq-capsule",
        "text": "Buyer avoids high MOQ vendors for seasonal capsule collections.",
        "category": "general",
        "type": "vendor_preference",
        "priority": 5,
    },
    {
        "doc_id": "buyer-seed-assortment-core-trend-experimental",
        "text": "Buyer usually keeps 50% of assortment in core products, 30% in trend products, and 20% in experimental products.",
        "category": "general",
        "type": "assortment_strategy",
        "priority": 5,
    },
    {
        "doc_id": "buyer-seed-outerwear-knitwear-delay-risk",
        "text": "Buyer considers delivery delays as High risk for outerwear and knitwear.",
        "category": "outerwear",
        "type": "risk_rule",
        "priority": 2,
    },
    {
        "doc_id": "buyer-seed-denim-medium-wash-controlled-qty",
        "text": "Buyer prefers medium washes and controlled quantities in denim for mid-market brands.",
        "category": "denim",
        "type": "quantity_rule",
        "priority": 5,
    },
    {
        "doc_id": "buyer-seed-rfq-moq-leadtime-quality",
        "text": "Buyer asks RFQ questions about MOQ, lead time, quality consistency, defect rate, and reorder flexibility.",
        "category": "general",
        "type": "rfq_rule",
        "priority": 5,
    },
    {
        "doc_id": "buyer-seed-demand-uncertainty-lower-qty",
        "text": "Buyer reduces order quantity when market demand is uncertain.",
        "category": "general",
        "type": "quantity_rule",
        "priority": 3,
    },
    {
        "doc_id": "buyer-seed-demand-vendor-strong-increase-qty",
        "text": "Buyer increases quantity only when demand signal and vendor reliability are both strong.",
        "category": "general",
        "type": "quantity_rule",
        "priority": 3,
    },
    {
        "doc_id": "buyer-seed-reorder-flexibility-casualwear",
        "text": "Buyer prioritizes reorder flexibility for fast-moving casualwear.",
        "category": "general",
        "type": "vendor_preference",
        "priority": 2,
    },
    {
        "doc_id": "buyer-seed-sizing-risk-by-category",
        "text": "Buyer treats inconsistent sizing as Medium to High risk depending on category.",
        "category": "general",
        "type": "risk_rule",
        "priority": 2,
    },
]


def _cleanup_legacy_seed_duplicates() -> None:
    collection = init_buyer_memory()
    if collection is None:
        return
    try:
        existing = collection.get(where={"source": "buyer_seed"})
        ids = list(existing.get("ids") or [])
    except Exception:
        return

    canonical_ids = {item["doc_id"] for item in SEED_FOOTPRINTS}
    legacy_ids = [item_id for item_id in ids if item_id not in canonical_ids]
    if not legacy_ids:
        return

    try:
        collection.delete(ids=legacy_ids)
    except Exception:
        return


def main() -> int:
    _cleanup_legacy_seed_duplicates()

    inserted = 0
    for index, item in enumerate(SEED_FOOTPRINTS, start=1):
        ok = add_buyer_footprint(
            item["text"],
            metadata={
                "doc_id": item["doc_id"],
                "source": "buyer_seed",
                "sequence": index,
                "category": item["category"],
                "type": item["type"],
                "priority": item["priority"],
            },
        )
        if ok:
            inserted += 1

    print(f"Buyer footprint seed completed: {inserted}/{len(SEED_FOOTPRINTS)} inserted.")
    return inserted


if __name__ == "__main__":
    main()
