# Changelog

## [0.7.0](https://github.com/danielcopper/memex-mcp/compare/v0.6.0...v0.7.0) (2026-12-17)


### ⚠ BREAKING CHANGES

* **knowledge:** Existing memory paths become read-only. Move personal profiles to the area root and place durable pages in wiki topics. Upgrade the server before adding workspace files to the repository. The search index rebuilds on upgrade.

### Features

* **knowledge:** limit writes to wiki pages and personal profiles ([#53](https://github.com/danielcopper/memex-mcp/issues/53)) ([52aa810](https://github.com/danielcopper/memex-mcp/commit/52aa810474ab7a0e9ba81d021b209954381c5f5d))

## [0.6.0](https://github.com/danielcopper/memex-mcp/compare/v0.5.1...v0.6.0) (2026-10-20)


### Features

* **embed:** keep the embedding model loaded with a configurable keep_alive ([#36](https://github.com/danielcopper/memex-mcp/issues/36)) ([9b5d4ea](https://github.com/danielcopper/memex-mcp/commit/9b5d4ea77e72995d4462f9d72e294b55420f7bfa)), closes [#35](https://github.com/danielcopper/memex-mcp/issues/35)

## [0.5.1](https://github.com/danielcopper/memex-mcp/compare/v0.5.0...v0.5.1) (2026-10-19)


### Bug Fixes

* **server:** read the profile only when memex is worth checking ([#33](https://github.com/danielcopper/memex-mcp/issues/33)) ([2c40ab8](https://github.com/danielcopper/memex-mcp/commit/2c40ab8aab21625ad518f28029049f3ad1ba2572)), closes [#32](https://github.com/danielcopper/memex-mcp/issues/32)

## [0.5.0](https://github.com/danielcopper/memex-mcp/compare/v0.4.0...v0.5.0) (2026-10-16)


### Features

* a main index for memory, and instructions on when to read and write ([#30](https://github.com/danielcopper/memex-mcp/issues/30)) ([45e81cd](https://github.com/danielcopper/memex-mcp/commit/45e81cd3d433c3073e45b866f66706d7d79060b9)), closes [#29](https://github.com/danielcopper/memex-mcp/issues/29)

## [0.4.0](https://github.com/danielcopper/memex-mcp/compare/v0.3.0...v0.4.0) (2026-10-15)


### Features

* accept tokens from further authentik providers ([#23](https://github.com/danielcopper/memex-mcp/issues/23)) ([97c98c4](https://github.com/danielcopper/memex-mcp/commit/97c98c4fe5771da56443b82905e5a16ee2cc55e9))

## [0.3.0](https://github.com/danielcopper/memex-mcp/compare/v0.2.0...v0.3.0) (2026-10-11)


### Features

* write notes through the server ([#21](https://github.com/danielcopper/memex-mcp/issues/21)) ([f809977](https://github.com/danielcopper/memex-mcp/commit/f809977786ae90415af91a6cecf7565a76efd9e7))

## [0.2.0](https://github.com/danielcopper/memex-mcp/compare/v0.1.3...v0.2.0) (2026-10-10)


### Features

* report the embedder and the clone's refresh in /healthz ([#20](https://github.com/danielcopper/memex-mcp/issues/20)) ([5cca94f](https://github.com/danielcopper/memex-mcp/commit/5cca94f149e9c3901103c55b874787c405b70531))


### Bug Fixes

* keep the clone remote's password out of git errors ([#16](https://github.com/danielcopper/memex-mcp/issues/16)) ([8511220](https://github.com/danielcopper/memex-mcp/commit/8511220320e5be55d9f6ce2cde26177d327882b5))
* read the embedding answer within a size limit and a total deadline ([#19](https://github.com/danielcopper/memex-mcp/issues/19)) ([89c0048](https://github.com/danielcopper/memex-mcp/commit/89c00488c219ec03d9be2fc7e62259a3ba48f2c5))

## [0.1.3](https://github.com/danielcopper/memex-mcp/compare/v0.1.2...v0.1.3) (2026-10-10)


### Bug Fixes

* make the auth and embedding log lines say what went wrong ([#15](https://github.com/danielcopper/memex-mcp/issues/15)) ([a03e984](https://github.com/danielcopper/memex-mcp/commit/a03e984e08ebac3245a2ded8c3a5d0d72a49763a))
* refuse config values that break the server at startup ([#13](https://github.com/danielcopper/memex-mcp/issues/13)) ([df869d6](https://github.com/danielcopper/memex-mcp/commit/df869d67eb7a63148463e2bcc17ae0544d2d7d8f))

## [0.1.2](https://github.com/danielcopper/memex-mcp/compare/v0.1.1...v0.1.2) (2026-10-09)


### Bug Fixes

* let cached jwks signing keys expire so revoked keys stop verifying ([#10](https://github.com/danielcopper/memex-mcp/issues/10)) ([441d3a1](https://github.com/danielcopper/memex-mcp/commit/441d3a1d00eb6b8e644c3313c257d202e90f6d28))

## [0.1.1](https://github.com/danielcopper/memex-mcp/compare/v0.1.0...v0.1.1) (2026-10-08)


### Bug Fixes

* refuse malformed key sets, embedder answers and config values with a clear error ([#8](https://github.com/danielcopper/memex-mcp/issues/8)) ([4e6f70e](https://github.com/danielcopper/memex-mcp/commit/4e6f70e8e58303c5d29b94ef9269873695c6b197))

## 0.1.0 (2026-10-08)


### Features

* serve a per-person markdown memory over mcp ([#1](https://github.com/danielcopper/memex-mcp/issues/1)) ([9822b66](https://github.com/danielcopper/memex-mcp/commit/9822b66ac893c49b235b6186795bef269f5996dc))


### Documentation

* **readme:** explain which signing key the authentik provider needs ([#4](https://github.com/danielcopper/memex-mcp/issues/4)) ([4a90f6c](https://github.com/danielcopper/memex-mcp/commit/4a90f6c0141129818e20e46c60b0330725cc8df3))
