6 of 6 test cases failed. The first ones:

Case test/000, inputs:
  X: float64, shape [20, 3], min -20.7404, max 46.6371
- out_0: 60 of 60 values differ; first difference at index [0, 0]: expected -6.105222212377091, got -3.876259997148163; max abs error 2.71, max rel error 13.4

Case test/001, inputs:
  X: float64, shape [50, 4], min -33.6323, max 47.6315
- out_0: 200 of 200 values differ; first difference at index [0, 0]: expected 0.6983417156928017, got 0.27524169780355356; max abs error 2.67, max rel error 171

Case test/002, inputs:
  X: float64, shape [150, 2], min -25.9681, max 50.2002
- out_0: 300 of 300 values differ; first difference at index [0, 0]: expected -0.6076139433183589, got -0.16727973955131858; max abs error 2.06, max rel error 18.3

Keep the program interface unchanged and reply with the whole corrected program in one ```cpp block.