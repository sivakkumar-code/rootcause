+++
id = "payment-provider-errors"
title = "Payment provider errors"
services = ["payments-api"]
tags = ["payments", "provider", "5xx", "third-party"]
+++

# Payment provider errors

## Symptoms
- payments-api returns errors for card payments; logs show 5xx or timeouts from the payment provider.
- Other services are healthy.

## Check
1. The provider's status page.
2. Error codes from the provider: our request (4xx) or their outage (5xx)?

## Remediation
1. Switch to the backup provider if one is configured.
2. Show customers a "try again later" message instead of failing checkout silently.
3. Open a ticket with the provider.
