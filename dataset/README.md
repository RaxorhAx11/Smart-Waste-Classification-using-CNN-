# Dataset Folder for Smart Waste Classification

Place your waste images here so that the structure looks like this:

```
garbage/
  cardboard/   <- Put cardboard images here (.jpg, .png, etc.)
  glass/       <- Put glass images here
  metal/       <- Put metal images here
  paper/       <- Put paper images here
  plastic/     <- Put plastic images here
  trash/       <- Put trash images here
```

- Each subfolder name is the **class label**.
- You can use any waste image dataset (e.g. from the internet or “Garbage Classification” datasets) and organize files into these six folders.
- Images will be automatically resized to **224×224** when loading in `train.py`.
- No Kaggle or external API is required; everything runs locally.
