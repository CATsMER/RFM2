# Dataset Directory

This directory keeps the small CDNOW demonstration dataset used by the default examples.

Expected transaction schema for custom datasets:

| column | meaning |
| --- | --- |
| `customer_id` | Stable customer identifier |
| `order_time` | Purchase timestamp or date |
| `order_amount` | Positive transaction amount |

Large downloaded archives and normalized screening data should stay out of version control:

- `dataset/raw/`
- `dataset/online/`
- `dataset/derived/`

Those paths are ignored by `.gitignore` and can be regenerated through the experiment scripts when needed.
