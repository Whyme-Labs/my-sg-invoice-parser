# MY/SG Invoice & Receipt Parser

An [OpenClaw](https://openclaw.org) skill that extracts structured data from Malaysian and Singaporean invoices and receipts.

## What it does

- Parses invoices in **Bahasa Malaysia, English, and Chinese**
- Detects **SST** (Malaysia: service 6%, sales 10%, tourism 8%)
- Detects **GST** (Singapore: 9%)
- Extracts vendor, line items, tax breakdown, and totals
- Returns accurate tax calculations via server-side utility

## Install

```bash
clawhub install my-sg-invoice-parser
```

## Pricing

**$0.02 USDT** per call via [SkillPay.me](https://skillpay.me) (95% to author, 5% platform fee).

## How it works

1. Agent reads `SKILL.md` for parsing instructions and tax heuristics
2. Worker charges billing and returns current MY/SG tax rates
3. Agent uses its own LLM to parse the invoice text/image
4. Returns structured JSON with vendor, items, tax, and totals

## Example output

```json
{
  "vendor": "Restoran Nasi Kandar Line Clear",
  "items": [
    {"description": "Nasi Campur", "quantity": 2, "unit_price": 12.50, "total": 25.00},
    {"description": "Teh Tarik", "quantity": 2, "unit_price": 3.50, "total": 7.00}
  ],
  "subtotal": 32.00,
  "tax_type": "MY_SST_service",
  "tax_amount": 1.92,
  "total": 33.92,
  "currency": "MYR"
}
```

## Tech Stack

TypeScript | Cloudflare Workers | SkillPay.me | ClawHub

## License

Private. All rights reserved.
