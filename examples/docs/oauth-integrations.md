# OAuth 2.0 integrations

## Authorization code flow

The user is redirected to the provider's consent screen. After approval the provider
redirects back with a short-lived authorization code, which the backend exchanges for an
access token and a refresh token. Always validate the `state` parameter to prevent CSRF.

## Token refresh

Access tokens usually expire after about an hour. When an API call fails with HTTP 401
because the token expired, use the refresh token to get a new access token, store it,
and retry the original request once. If the refresh itself fails, mark the connection as
disconnected and ask the user to reconnect.

## Storing secrets

Never log access or refresh tokens. Encrypt them at rest and scope them to the
minimum permissions the integration needs.
