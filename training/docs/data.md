# Data and checkpoint locations

Use the original downloads without conversion. Follow each provider's terms. Save each file at the path shown, including ZIP files. The three USGS mosaics total about 14.5 GB.

| Source | Save as |
|---|---|
| [HeadCraters.csv](https://raw.githubusercontent.com/silburt/DeepMoon/master/catalogues/HeadCraters.csv) | `raw/moon/HeadCraters.csv` |
| [LROCCraters.csv](https://raw.githubusercontent.com/silburt/DeepMoon/master/catalogues/LROCCraters.csv) | `raw/moon/LROCCraters.csv` |
| [rob2020.zip](https://craters.sjrdesign.net/Catalog_Mars_Release_2020_1kmPlus_FullMorphData.csv.zip) | `raw/mola/rob2020.zip` |
| [catalogue.txt](https://data.mendeley.com/public-files/datasets/35nvbpfggx/files/a9751d05-4ceb-4548-b545-7ba0a98f0c8f/file_downloaded) | `raw/mercury/catalogue.txt` |
| [ceres_dawn_fc2_craterdatabase_zeilnhofer_2020_v2.zip](https://astrogeology.usgs.gov/ckan/dataset/6c684fc5-91e2-4381-9d72-15dd5e02cdcf/resource/9ffe7225-0d7c-42db-ac3b-bb2a2320d67b/download/ceres_dawn_fc2_craterdatabase_zeilnhofer_2020_v2.zip) | `raw/ceres63/product/ceres_dawn_fc2_craterdatabase_zeilnhofer_2020_v2.zip` |
| [Ceres_HAMO_mosaic_global.tif](https://dawngis.dlr.de/data/Ceres/mosaics/HAMO/clear/Ceres_HAMO_mosaic_global.tif) | `raw/ceres63/product/Ceres_HAMO_mosaic_global.tif` |
| [Moon mosaic](https://planetarymaps.usgs.gov/mosaic/Lunar_LRO_LROC-WAC_Mosaic_global_100m_June2013.tif) | `raw/mosaics/Lunar_LRO_LROC-WAC_Mosaic_global_100m_June2013.tif` |
| [Mars mosaic](https://planetarymaps.usgs.gov/mosaic/Mars_Viking_MDIM21_Mosaic_global_232m.tif) | `raw/mosaics/Mars_Viking_MDIM21_Mosaic_global_232m.tif` |
| [Mercury mosaic](https://planetarymaps.usgs.gov/mosaic/Mercury_MESSENGER_MDIS_Basemap_BDR_Mosaic_Global_166m.tif) | `raw/mosaics/Mercury_MESSENGER_MDIS_Basemap_BDR_Mosaic_Global_166m.tif` |

For Ceres choose [HAMO → clear filter → global → GeoTiff](https://dawngis.dlr.de/data/Ceres/mosaic_ceres.php). For Mars the image is Viking MDIM 2.1. The internal name `mola` identifies the Mars grid.

For the MOMO run, obtain [MOMO ViT-B/16](https://huggingface.co/Mirali33/MOMO/tree/main/vit-b-16) and save the original `momo.pth` at `weights/MOMO/vit-b-16/momo.pth`. The script checks its SHA-256 before loading.

For the DINOv3 run, obtain [DINOv3 ViT-B/16](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m) under the provider's access terms. Place `model.safetensors`, `config.json` and `preprocessor_config.json` in `weights/dinov3-vitb16-lvd1689m/`. The script verifies all three checksums. Do not substitute a different checkpoint.

Keep the original bytes. The preparation step writes crops under raw/optical84 and metadata under raw/mola. Use a writable raw directory. The source manifest checks the six small products and the 304 crops extracted locally from the three large mosaics.

## Reuse local crops

If you previously ran preparation, keep the complete `raw/optical84/<body>/raw/` crop folders. For each of lunar, mercury and mola, the original USGS mosaic is optional when all registered crops for that body are present. Each crop must pass its SHA-256 check. A missing crop requires the original mosaic. A corrupt crop stops preparation. Move the bad file aside and restore the correct mosaic or a verified crop. The five catalogs and Ceres TIFF are always required.
