import { test } from "node:test";
import assert from "node:assert/strict";
import { Cart } from "../src/cart.js";

test("adding the same item twice adds to its quantity", () => {
  const cart = new Cart().add("milk", 129).add("milk", 129, 2);
  assert.equal(cart.lines.length, 1);
  assert.equal(cart.subtotal(), 387);
});

test("remove drops the line", () => {
  const cart = new Cart().add("bread", 250).add("eggs", 320).remove("bread");
  assert.deepEqual(cart.summary(), ["1 x eggs @ €3.20"]);
});
