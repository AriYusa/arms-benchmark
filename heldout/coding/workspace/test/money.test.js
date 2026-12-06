import { test } from "node:test";
import assert from "node:assert/strict";
import { formatPrice, parsePrice } from "../src/money.js";

test("formatPrice pads cents", () => {
  assert.equal(formatPrice(905), "€9.05");
  assert.equal(formatPrice(-50, "USD"), "-$0.50");
});

test("parsePrice reads both separators", () => {
  assert.equal(parsePrice("€3,20"), 320);
  assert.equal(parsePrice("12.5"), 1250);
});
