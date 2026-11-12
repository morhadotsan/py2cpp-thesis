6 of 6 test cases failed. The first ones:

Case test/000, inputs:
  X: float64, shape [20, 3], min -20.7404, max 46.6371
- out_0: 60 of 60 values differ; first difference at index [0, 0]: expected -6.105222212377091, got -2.1922191502976287; max abs error 4.38, max rel error 1.75

Case test/001, inputs:
  X: float64, shape [50, 4], min -33.6323, max 47.6315
- out_0: 200 of 200 values differ; first difference at index [0, 0]: expected 0.6983417156928017, got 0.05821657950822715; max abs error 3.85, max rel error 8.31

Case test/002, inputs:
  X: float64, shape [150, 2], min -25.9681, max 50.2002
- out_0: 300 of 300 values differ; first difference at index [0, 0]: expected -0.6076139433183589, got -0.22596404919211166; max abs error 3.73, max rel error 113

Keep the program interface unchanged and reply with the whole corrected program in one ```cpp block.