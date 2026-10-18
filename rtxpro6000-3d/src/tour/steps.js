// Guided tours, one per view (keys must match VIEWS in ../views.js). Field and selector reference:
// see the physical-3d starter's steps.js header (title, text, sources, display, dir, zoom, frame,
// tags, flows; selectors { id }, { id, key }, { id, instances }, { virtual, label }).
import { STACK_STEPS } from './tours/stack.js';
import { SM_STEPS } from './tours/sm.js';
import { MMA_STEPS } from './tours/mma.js';
import { DIE_STEPS } from './tours/die.js';
import { CARD_STEPS } from './tours/card.js';

export const TOURS = { stack: STACK_STEPS, sm: SM_STEPS, mma: MMA_STEPS, die: DIE_STEPS, card: CARD_STEPS };
