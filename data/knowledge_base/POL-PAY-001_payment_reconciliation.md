---
policy_id: POL-PAY-001
title: Payment Reconciliation Policy
version: "1.0"
effective_date: "2026-01-01"
policy_category: payment
---

## Section 1: Payment Deducted but Order Unpaid
When a customer's payment record shows `deducted` or `settled` while the corresponding order status remains `unpaid`, the agent must not ask the customer to pay again. Instead, the mismatch must be flagged for payment reconciliation using the transaction reference (`transaction_ref`) and payment ID.

## Section 2: Pending Authorizations
A `pending` authorization hold is not a settled charge. Pending holds typically expire automatically within 3 to 5 business days depending on the card issuer. Duplicate refunds must never be issued for pending holds.

## Section 3: Duplicate Payments
If two `settled` payment records exist for the same order ID and amount, the duplicate settled charge is eligible for reconciliation and refund after verification by billing support.
