# Contributing to Glacier.Serve

Thank you for contributing to Glacier.Serve.

## Getting Started

- [.NET 10 SDK](https://dotnet.microsoft.com/download)

Build and test locally:

```bash
git clone https://github.com/ian-cowley/Glacier.Serve.git
cd Glacier.Serve
dotnet build -c Release
dotnet test -c Release
```

## Development Workflow

1. Fork the repository on GitHub.
2. Create a feature branch from `main` (`fix/<slug>`, `feat/<slug>`, or `docs/<slug>`).
3. Run the local build and test commands above before opening a Pull Request.
4. Never commit API keys, tokens, `.env` files, or personal local paths.

## Code Standards

- Keep hot paths allocation-free (`Span<T>`, `ReadOnlySpan<T>`, `ArrayPool<T>`).
- Keep `<TreatWarningsAsErrors>true</TreatWarningsAsErrors>` clean with zero warnings.
- Add unit tests for every bug fix or new public API.

## Pull Request Process

1. Open an issue describing the bug or enhancement.
2. Reference the issue in your Pull Request (`Fixes #<number>` or `Closes #<number>`).
3. Verify all GitHub Actions checks pass cleanly.

## License

By contributing, you agree that your contributions are licensed under the MIT License (`LICENSE`).
