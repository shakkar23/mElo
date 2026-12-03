# mElo

An implementation of [Re-evaluating Evaluation](https://arxiv.org/abs/1806.02643) which introduces multidimensional Elo ratings: each player has an Elo rating plus a vector used to model matchup-specific strengths. Included trainers demonstrate cyclic matchups with Rock Paper Scissors and Rock Paper Scissors Lizard Spock, alongside a trainer for recorded winner/loser pairs.

## Build and run

Use a recent CMake release with C++23 support and a C++23 compiler and standard library. The CSV and JSON headers are included in the source tree.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target mElo
cd build/mElo
./mElo
```

These paths assume a single-configuration generator. On Windows, use `mElo.exe`; multi-configuration generators may put it in a `Release/` directory.

The current `main()` calls `rpsls::trainer()`. It trains on Rock Paper Scissors Lizard Spock outcomes and prints learned vectors, predicted matchups, actual outcomes, and Elo values. It does not read a CSV by default.

## Try another dataset

Change the call in `mElo/main.cpp` and rebuild:

- `rps::trainer()`: Rock Paper Scissors demo.
- `rpsls::trainer()`: Rock Paper Scissors Lizard Spock demo.
- `arbitrary::trainer()`: train from the files under `assets/`.

For the arbitrary trainer, `assets/games.csv` stores winner and loser IDs as pairs, with the winner on the left. See [assets/readme.md](assets/readme.md) for the row format and `mElo/all_games/arbitrary.hpp` for loading and persistence. Run with the intended `assets/` directory in the working directory; CMake copies it into `build/mElo/` during configuration. The arbitrary trainer writes rating and player-map files, so use a copy of your input data when experimenting.

## Source

- `mElo/mElo/predict.*`: matchup prediction.
- `mElo/mElo/update_c.*`: rating/vector updates.
- `mElo/mElo/construct_omega.*`: interaction matrix construction.
- `mElo/mElo/types.hpp`, `math.hpp`, `Number.hpp`: numeric types and operations.
- `mElo/all_games/`: demos and recorded-game trainer.

## License

See [LICENSE.txt](LICENSE.txt).
