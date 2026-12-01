# Fork release checklist

This fork is distributed by Git revision. The retained upstream package names
are for dependency replacement, not registry publication; every fork package
has publication disabled in its manifest. Do not publish under the upstream
package names or push tags/releases to the upstream repository.

- [ ] Start from the current protected `main` and prepare version changes in a PR.
- [ ] If changing the codec version, update `workspace.package.version`, both
      matching workspace path-dependency requirements, the standalone cdylib's
      version and both of its path-dependency requirements, and the Flate2
      facade's codec dependency requirement. The Flate2 facade's own package
      version is a separate API identity.
- [ ] Regenerate affected lockfiles with the pinned toolchain and review the
      exact diff. Avoid unrelated dependency updates.
- [ ] Pass routine, strict, optional-codec and relevant target checks on the
      actual revision. Keep builds in a dedicated output directory and use
      the configured managed compiler cache.
- [ ] Merge via branch protection. Verify the merged tree and sync `main`.
- [ ] If a named release is requested, create a signed tag on that exact merged
      revision and push it to the fork's origin. Use the fork's
      [release page](https://github.com/codeandsolder/zlib-rs-fast/releases/new)
      to publish notes and any explicitly built artifacts.
- [ ] Record the source revision, compiler, feature set and target for each
      distributed artifact; remove temporary build products after verification.

A successful PR does not require creating a release. Do not run redundant
release-profile builds solely for an ordinary documentation or source change.
