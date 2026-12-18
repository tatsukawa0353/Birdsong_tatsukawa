"""A layout check must reject clipped text and accept undrawn outer ticks."""
import unittest
import matplotlib.pyplot as plt
from Deeplearning.plot_style import context
from Deeplearning.issue31_figures import validate_canvas


class CanvasAudit(unittest.TestCase):
    def test_out_of_range_ticks_are_not_rendered(self):
        with context():
            fig, ax = plt.subplots(figsize=(20, 15))
            try:
                ax.plot([0, 1], [-1, 1])
                ax.set(xlim=(0, 1), ylim=(-1, 1.05), xlabel='Time [s]', ylabel='Autocorrelation')
                result = validate_canvas(fig)
                self.assertFalse(result['text_clipping'])
            finally:
                plt.close(fig)

    def test_actual_clipped_text_is_rejected(self):
        with context():
            fig, ax = plt.subplots(figsize=(20, 15))
            try:
                fig.text(-.25, .5, 'clipped label')
                with self.assertRaisesRegex(AssertionError, 'Clipped text'):
                    validate_canvas(fig)
            finally:
                plt.close(fig)


if __name__ == '__main__':
    unittest.main(verbosity=2)
