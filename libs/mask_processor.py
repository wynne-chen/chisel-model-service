import numpy as np

BGR = tuple[int, int, int]


class MaskProcessor:
    @staticmethod
    def mask_area(mask: np.ndarray, total_area: float) -> float:
        if mask.size == 0:
            return 0.0

        return (np.count_nonzero(mask) / mask.size) * total_area

    @staticmethod
    def generate_labeled_masks(
        masks_dictionary: dict[str, np.ndarray]
    ) -> dict[str, np.ndarray]:
        """
        For each pixel, find which category has the highest mask value and assign
        that pixel exclusively to that category. This resolves overlapping masks.

        Memory optimization: Instead of stacking all masks into one N×H×W array
        (which would use ~6.5MB for 4 categories at 1280×1280), we iterate through
        categories and track the current winner at each pixel. This uses only
        2×H×W (~3.2MB) regardless of category count.
        """
        categories = list(masks_dictionary.keys())
        if not categories:
            return {}

        shape = masks_dictionary[categories[0]].shape

        # winning_category_index[y,x] = index of category with highest value at (x,y)
        # -1 means no category has claimed this pixel yet (all values were 0)
        winning_category_index = np.full(shape, -1, dtype=np.int8)

        # highest_value_seen[y,x] = the highest mask value seen at (x,y) so far
        highest_value_seen = np.zeros(shape, dtype=np.uint8)

        # Iterate categories: if this mask beats the current max, it becomes the winner
        for category_index, category in enumerate(categories):
            mask = masks_dictionary[category]
            pixels_where_this_wins = mask > highest_value_seen
            winning_category_index[pixels_where_this_wins] = category_index
            np.maximum(highest_value_seen, mask, out=highest_value_seen)

        # Convert winner indices to per-category binary masks
        labeled_masks_dictionary: dict[str, np.ndarray] = {}
        for category_index, category in enumerate(categories):
            is_winner = winning_category_index == category_index
            labeled_masks_dictionary[category] = is_winner.astype(np.uint8) * 255

        del winning_category_index, highest_value_seen
        return labeled_masks_dictionary

    @staticmethod
    def create_coloured_masks(
        labeled_masks_dictionary: dict[str, np.ndarray],
        colour_dictionary: dict[str, BGR],
    ) -> dict[str, np.ndarray]:
        """
        Convert per-category binary masks into per-category BGRA overlay masks.
        """

        coloured_masks_dictionary: dict[str, np.ndarray] = {}

        for category, binary_mask in labeled_masks_dictionary.items():
            colour = colour_dictionary[category]
            active = binary_mask > 0

            bgra = np.zeros((*binary_mask.shape, 4), dtype=np.uint8)
            bgra[active, :3] = colour
            bgra[active, 3] = 255

            coloured_masks_dictionary[category] = bgra

        return coloured_masks_dictionary
