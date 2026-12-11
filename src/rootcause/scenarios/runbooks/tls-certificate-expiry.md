+++
id = "tls-certificate-expiry"
title = "TLS certificate expired"
services = ["checkout-api", "payments-api"]
tags = ["tls", "certificate", "ssl", "handshake"]
+++

# TLS certificate expired

## Symptoms
- Calls fail with `certificate has expired` or `SSL handshake failed`, starting at an exact time.
- All clients fail at once; nothing was deployed.

## Check
1. The certificate's expiry date (`openssl s_client -connect host:443`).
2. Did automatic renewal run, and did it fail?

## Remediation
1. Renew the certificate and reload the service.
2. Fix the renewal job and add an alert 14 days before expiry.
