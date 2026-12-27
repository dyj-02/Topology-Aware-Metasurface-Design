# Publishing the repository

1. Extract Code.zip in an empty directory. Use its contents as the Git repository root, including .gitignore and .gitattributes. Preserve the original Python and JSON file bytes for hash verification.
2. Publish Training_Database.zip and Pretrained_Weights.zip as GitHub Release assets. Keep the original filenames. Do not commit data/ or weights/ to Git.
3. Publish SHA256SUMS.txt alongside the assets. Its Code.zip entry refers to the packaged source archive, not GitHub's automatically generated source downloads.
4. Confirm licensing and redistribution permissions before public release. No license is assigned by the packaging step.
