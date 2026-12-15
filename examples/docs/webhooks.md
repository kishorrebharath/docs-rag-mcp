# Webhooks

## Verifying signatures

Each webhook request carries a signature header. Compute an HMAC of the raw body with the
shared secret and compare it in constant time before trusting the payload.

## Retries and idempotency

Providers retry failed deliveries with exponential backoff, so the same event can arrive
more than once. Store each event ID and skip events that were already processed. Respond
with HTTP 200 quickly and do slow work in a background job, otherwise the provider times
out and retries again.
