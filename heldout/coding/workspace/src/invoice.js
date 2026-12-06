import { applyDiscount } from "./cart.js";
import { formatPrice } from "./money.js";

const VAT_PERCENT = 21;

export function invoice(cart, { code } = {}) {
  const net = applyDiscount(cart.subtotal(), code);
  const vat = Math.round((net * VAT_PERCENT) / 100);
  return [
    ...cart.summary(),
    `Net: ${formatPrice(net, cart.currency)}`,
    `VAT ${VAT_PERCENT}%: ${formatPrice(vat, cart.currency)}`,
    `Total: ${formatPrice(net + vat, cart.currency)}`,
  ].join("\n");
}
