# Вейвлет-обработка 
import numpy as np
import pywt

MAD_NORMAL_CONSTANT = 0.6744897501960817


def _decompose(ch, wavelet, level):
    return pywt.wavedec2(ch, wavelet, mode="symmetric", level=level)


def _reconstruct(coeffs, wavelet, shape):
    rec = pywt.waverec2(coeffs, wavelet, mode="symmetric")
    return rec[:shape[0], :shape[1]]


def _valid_level(ch, wavelet, requested_level):
    # Ограничивает уровень разложения допустимым размером изображения
    max_level = int(pywt.dwtn_max_level(ch.shape, wavelet))
    return max(0, min(int(requested_level), max_level))


def estimate_noise_sigma(ch, wavelet="sym4"):
    # MAD-оценка стандартного отклонения шума по cD1
    ch = np.asarray(ch, dtype=np.float32)
    _, (_, _, cD1) = pywt.dwt2(ch, wavelet, mode="symmetric")
    median = np.median(cD1)
    mad = np.median(np.abs(cD1 - median))
    return float(mad / MAD_NORMAL_CONSTANT)


def bayes_shrink_channel(ch, wavelet="sym4", level=4, sigma_n=None, scale=1.0):
    # Подавляет шум в каждом вейвлет-поддиапазоне методом BayesShrink
    ch = np.asarray(ch, dtype=np.float32)
    actual_level = _valid_level(ch, wavelet, level)
    if actual_level < 1:
        return ch.copy()

    coeffs = _decompose(ch, wavelet, actual_level)
    if sigma_n is None:
        sigma_n = estimate_noise_sigma(ch, wavelet)
    sigma_n = max(float(sigma_n), 0.0)
    noise_var = sigma_n ** 2

    new_coeffs = [coeffs[0]]
    for details in coeffs[1:]:
        thresholded_details = []
        for detail_band in details:
            sigma_y2 = float(np.var(detail_band))
            sigma_x = np.sqrt(max(sigma_y2 - noise_var, 0.0))
            if sigma_x > 1e-12:
                threshold = noise_var / sigma_x
            else:
                # При отсутствии заметной сигнальной дисперсии удаляем детали
                threshold = float(np.max(np.abs(detail_band)))
            thresholded_details.append(
                pywt.threshold(detail_band, float(scale) * threshold, mode="soft")
            )
        new_coeffs.append(tuple(thresholded_details))

    return _reconstruct(new_coeffs, wavelet, ch.shape).astype(np.float32)


def wavelet_denoise_rgb(img, wavelet="sym4", level=4, scale=1.0):
    # BayesShrink по каналам YCrCb с отдельной оценкой шума в каждом канале
    import cv2

    source = np.clip(img, 0, 1).astype(np.float32)
    ycc = cv2.cvtColor(source, cv2.COLOR_RGB2YCrCb)
    denoised = np.stack(
        [bayes_shrink_channel(ycc[..., channel], wavelet, level, scale=scale)
         for channel in range(3)],
        axis=2,
    )
    return np.clip(cv2.cvtColor(denoised, cv2.COLOR_YCrCb2RGB), 0, 1).astype(np.float32)


def wavelet_detail_boost(img, gains=(0.94, 1.04, 1.07), wavelet="sym4"):
    # Избирательная коррекция деталей на канале яркости Y
    import cv2

    source = np.clip(img, 0, 1).astype(np.float32)
    ycc = cv2.cvtColor(source, cv2.COLOR_RGB2YCrCb)
    gains = tuple(float(value) for value in gains)
    level = _valid_level(ycc[..., 0], wavelet, len(gains))
    if level < 1:
        return source.copy()

    # При ограничении уровня сохраняем первые коэффициенты списка L1, L2, ...
    used_gains = gains[:level]
    coeffs = _decompose(ycc[..., 0], wavelet, level)
    enhanced_coeffs = [coeffs[0]]
    for index, detail_tuple in enumerate(coeffs[1:]):
        gain = used_gains[level - 1 - index]
        enhanced_coeffs.append(tuple(band * gain for band in detail_tuple))

    ycc[..., 0] = _reconstruct(enhanced_coeffs, wavelet, ycc.shape[:2])
    result = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)
    return np.clip(result, 0, 1).astype(np.float32)


def compress_keep_fraction(ch, keep, wavelet="sym4", level=4):
    # Сжатие оставляет долю keep крупнейших по модулю коэффициентов
    coeffs = _decompose(ch, wavelet, level)
    arr, slices = pywt.coeffs_to_array(coeffs)
    threshold = np.quantile(np.abs(arr), 1 - keep)
    arr_kept = np.where(np.abs(arr) >= threshold, arr, 0)
    reconstructed_coeffs = pywt.array_to_coeffs(
        arr_kept, slices, output_format="wavedec2"
    )
    return _reconstruct(reconstructed_coeffs, wavelet, ch.shape)


def subband_energies(ch, wavelet="sym4", level=4):
    # Доли энергии деталей по уровням и ориентациям (H, V, D)
    actual_level = _valid_level(np.asarray(ch), wavelet, level)
    if actual_level < 1:
        return {}
    coeffs = _decompose(ch, wavelet, actual_level)
    energies = {}
    total_energy = 0.0
    for index, detail_tuple in enumerate(coeffs[1:]):
        level_number = actual_level - index
        band_energy = tuple(float(np.sum(band ** 2)) for band in detail_tuple)
        energies[f"L{level_number}"] = band_energy
        total_energy += sum(band_energy)
    if total_energy <= 1e-12:
        return {key: (0.0, 0.0, 0.0) for key in energies}
    return {
        key: tuple(value / total_energy for value in band_values)
        for key, band_values in energies.items()
    }
