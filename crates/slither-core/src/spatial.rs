//! Fixed-grid spatial hash for O(1) broad-phase collision detection and raycast queries.
//!
//! Implemented as a flat intrusive linked-list grid (`cell_heads`, `next`, `entries`)
//! so clearing and rebuilding every tick requires zero heap allocations after warmup.

/// An entry stored in the spatial hash grid.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GridEntry {
    /// Primary owner index (e.g. snake index in `World::snakes`, or pellet index in `World::pellets`).
    pub owner_idx: u32,
    /// Secondary sub-index (e.g. segment index within a snake, or `0` for pellets).
    pub sub_idx: u32,
    pub x: f32,
    pub y: f32,
    pub radius: f32,
}

/// Fixed-size 2D uniform spatial hash covering `[-half_extent, half_extent]` on both axes.
#[derive(Debug, Clone)]
pub struct SpatialGrid {
    origin: f32,
    inv_cell_size: f32,
    cell_size: f32,
    grid_dim: usize,
    /// Head entry index for each cell, or `-1` if empty.
    cell_heads: Vec<i32>,
    /// Next entry index in the same cell's linked list, or `-1` for end.
    next: Vec<i32>,
    /// Flat contiguous storage of all inserted entries this tick.
    entries: Vec<GridEntry>,
}

impl SpatialGrid {
    /// Creates a new `SpatialGrid` covering `[-arena_radius - margin, arena_radius + margin]`.
    pub fn new(arena_radius: f32, cell_size: f32) -> Self {
        let cell_size = cell_size.max(8.0);
        // Add a small padding margin so snakes slightly past the boundary still hash cleanly.
        let half_extent = arena_radius + cell_size * 2.0;
        let grid_dim = ((half_extent * 2.0) / cell_size).ceil() as usize;
        let grid_dim = grid_dim.max(1);
        let origin = -half_extent;

        Self {
            origin,
            inv_cell_size: 1.0 / cell_size,
            cell_size,
            grid_dim,
            cell_heads: vec![-1; grid_dim * grid_dim],
            next: Vec::with_capacity(2048),
            entries: Vec::with_capacity(2048),
        }
    }

    #[inline]
    pub fn cell_size(&self) -> f32 {
        self.cell_size
    }

    #[inline]
    pub fn grid_dim(&self) -> usize {
        self.grid_dim
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Clears all entries in O(cells) without deallocating any backing memory.
    #[inline]
    pub fn clear(&mut self) {
        self.cell_heads.fill(-1);
        self.next.clear();
        self.entries.clear();
    }

    /// Maps a world coordinate to a clamped cell index in `[0, grid_dim - 1]`.
    #[inline]
    pub fn coord_to_cell(&self, v: f32) -> usize {
        let c = ((v - self.origin) * self.inv_cell_size).floor() as isize;
        c.clamp(0, (self.grid_dim - 1) as isize) as usize
    }

    /// Inserts an entry at its center `(x, y)` in O(1).
    #[inline]
    pub fn insert(&mut self, entry: GridEntry) {
        let cx = self.coord_to_cell(entry.x);
        let cy = self.coord_to_cell(entry.y);
        let cell_idx = cy * self.grid_dim + cx;

        let entry_idx = self.entries.len() as i32;
        self.entries.push(entry);
        self.next.push(self.cell_heads[cell_idx]);
        self.cell_heads[cell_idx] = entry_idx;
    }

    /// Visits every entry in all grid cells overlapping the AABB `[x - radius, x + radius] x [y - radius, y + radius]`.
    ///
    /// Note: callers that need exact circle overlap should include the maximum possible
    /// entry radius in `query_radius` so no overlapping entry in an adjacent cell is missed.
    #[inline]
    pub fn query_aabb<F>(&self, x: f32, y: f32, half_extent: f32, mut visit: F)
    where
        F: FnMut(&GridEntry),
    {
        let min_cx = self.coord_to_cell(x - half_extent);
        let max_cx = self.coord_to_cell(x + half_extent);
        let min_cy = self.coord_to_cell(y - half_extent);
        let max_cy = self.coord_to_cell(y + half_extent);

        for cy in min_cy..=max_cy {
            let row_offset = cy * self.grid_dim;
            for cx in min_cx..=max_cx {
                let mut idx = self.cell_heads[row_offset + cx];
                while idx >= 0 {
                    let u = idx as usize;
                    visit(&self.entries[u]);
                    idx = self.next[u];
                }
            }
        }
    }

    /// Visits every entry in all grid cells overlapping the AABB, stopping early if `visit` returns `true`.
    #[inline]
    pub fn query_aabb_until<F>(&self, x: f32, y: f32, half_extent: f32, mut visit: F) -> bool
    where
        F: FnMut(&GridEntry) -> bool,
    {
        let min_cx = self.coord_to_cell(x - half_extent);
        let max_cx = self.coord_to_cell(x + half_extent);
        let min_cy = self.coord_to_cell(y - half_extent);
        let max_cy = self.coord_to_cell(y + half_extent);

        for cy in min_cy..=max_cy {
            let row_offset = cy * self.grid_dim;
            for cx in min_cx..=max_cx {
                let mut idx = self.cell_heads[row_offset + cx];
                while idx >= 0 {
                    let u = idx as usize;
                    if visit(&self.entries[u]) {
                        return true;
                    }
                    idx = self.next[u];
                }
            }
        }
        false
    }
}
