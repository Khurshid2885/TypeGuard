# TypeGuard data format

Each participant produces one JSON file from `collect/index.html`.

## Phrases

| Block | Layout | Phrase | Valid tries needed |
|---|---|---|---|
| `latin` | English (US) | `.tie5Roanl` | 30 |
| `cyrillic` | Russian | `лимон5Каша` | 20 |

`.tie5Roanl` is the same password as in the CMU dataset, so our data can be compared with it.

## File structure

```json
{
  "participant_id": "P01",
  "keyboard": "laptop",
  "platform": "MacIntel",
  "started_at": "2026-12-04T09:00:00.000Z",
  "finished_at": "2026-12-04T09:10:00.000Z",
  "blocks": [
    {
      "id": "latin",
      "target": ".tie5Roanl",
      "attempts": [
        {
          "attempt_no": 1,
          "typed": ".tie5Roanl",
          "valid": true,
          "error_reason": "",
          "events": [
            {"type": "down", "key": ".", "code": "Period", "t": 10512.3},
            {"type": "up",   "key": ".", "code": "Period", "t": 10601.8}
          ]
        }
      ]
    }
  ]
}
```

- `t` is a time in milliseconds. Only differences between times matter.
- `error_reason` is `""` (valid), `typo`, `used_backspace` or `wrong_layout`.
- **All tries are kept, including wrong ones.** The cleaning step removes invalid tries
  (this is our "before and after" example).

## Features (computed later from the events)

- **Hold time (H):** key up − key down, for the same key.
- **Down-down time (DD):** key down of the next key − key down of this key.
- **Up-down time (UD):** key down of the next key − key up of this key (can be negative).

These are the same three feature types as in the CMU dataset.
