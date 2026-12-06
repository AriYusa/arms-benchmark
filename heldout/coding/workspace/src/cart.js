import { formatPrice } from "./money.js";

const DISCOUNT_CODES = { WELCOME10: 10, STAFF25: 25 };

export class Cart {
  constructor(currency = "EUR") {
    this.currency = currency;
    this.lines = [];
  }

  add(name, unitCents, quantity = 1) {
    if (quantity <= 0) throw new Error("quantity must be positive");
    const line = this.lines.find((l) => l.name === name);
    if (line) line.quantity += quantity;
    else this.lines.push({ name, unitCents, quantity });
    return this;
  }

  remove(name) {
    this.lines = this.lines.filter((l) => l.name !== name);
    return this;
  }

  subtotal() {
    return this.lines.reduce((sum, l) => sum + l.unitCents * l.quantity, 0);
  }

  summary() {
    return this.lines.map((l) => `${l.quantity} x ${l.name} @ ${formatPrice(l.unitCents, this.currency)}`);
  }
}

// Returns the total after the discount code, rounded down to whole cents. Unknown codes give no discount.
export function applyDiscount(totalCents, code) {
  const percent = DISCOUNT_CODES[code?.toUpperCase()] ?? 0;
  return totalCents - Math.floor((totalCents * percent) / 100);
}
