---
policy_id: POL-DEL-001
title: Delivery and Shipment Policy
version: "1.0"
effective_date: "2026-01-01"
policy_category: delivery
---

## Section 1: Tracking and Transit Updates
When a shipment has a tracking number, the agent should provide the current shipment status and estimated delivery date. If `estimated_delivery` is unavailable, the agent must state that an estimate is not yet available rather than guessing a date.

## Section 2: Weather and Carrier Delays
When a delivery shows `delayed` with a `weather_delay` or carrier exception, customers should allow 48 hours past the revised estimated delivery date before opening a lost-shipment investigation.

## Section 3: Lost Shipments
If tracking shows no movement for 7 consecutive days or marks `delivered` with no package received after 48 hours, the case must be escalated for a carrier trace or replacement review.
