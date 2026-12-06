// Prices are kept as whole cents to avoid floating point errors.

const SYMBOLS = { EUR: "€", USD: "$", GBP: "£" };

export function formatPrice(cents, currency = "EUR") {
  const symbol = SYMBOLS[currency] ?? `${currency} `;
  const sign = cents < 0 ? "-" : "";
  const abs = Math.abs(cents);
  return `${sign}${symbol}${Math.floor(abs / 100)}.${String(abs % 100).padStart(2, "0")}`;
}

export function parsePrice(text) {
  const match = /^-?\D*(\d+)(?:[.,](\d{1,2}))?$/.exec(text.trim());
  if (!match) throw new Error(`not a price: ${text}`);
  const cents = Number(match[1]) * 100 + Number((match[2] ?? "0").padEnd(2, "0"));
  return text.trim().startsWith("-") ? -cents : cents;
}
