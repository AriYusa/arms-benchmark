import { formatPrice } from "./money.js";

// sales: [{ day: "2026-11-02", cents: 1250 }, ...]
export function dailyReport(sales, currency = "EUR") {
  const byDay = new Map();
  for (const sale of sales) byDay.set(sale.day, (byDay.get(sale.day) ?? 0) + sale.cents);
  return [...byDay.entries()]
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([day, cents]) => `${day}: ${formatPrice(cents, currency)}`);
}
